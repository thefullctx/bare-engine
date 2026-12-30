//! Connection-independent inference scheduling.

use std::borrow::Cow;
use std::collections::VecDeque;
use std::io::ErrorKind;
use std::net::TcpStream;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{mpsc, Arc, Mutex, OnceLock, Weak};
use std::time::{Duration, Instant};

use crate::checkpoints::{self, CheckpointError, CheckpointSelectorDto, RestoreCheckpointRequest, SaveCheckpointRequest};
use crate::metrics::OverlapStamp;
use crate::monitor::MonitoredRequest;
use crate::power::{NVML_INTEGRATED, NVML_TRAPEZOIDAL};
use crate::xray::{TokenChannel, TokenSource, XrayEvent, XrayToken};
use crate::{
    GenerateParams, GenerateStats, InferenceBackend, RequestTimings, ResponseFormat, ServerMetrics,
    StreamEvent, WireChat,
};

/// Decode-interval GPU energy for one exclusive single-stream generation.
///
/// This stays off `GenerateStats`. `bare-cli` builds that struct with an exhaustive
/// literal, so a new field there would break the other crate.
#[derive(Clone, Copy, Debug)]
pub struct DecodeGpuEnergy {
    pub(crate) decode_gpu_joules: f64,
    pub(crate) decode_gpu_watts: f64,
    pub(crate) gpu_tok_per_j: f64,
    pub(crate) method: &'static str,
}

pub enum ServerChunk {
    Event(usize, StreamEvent),
    /// Energy is `None` when the interval was shared, prefill-only, or unmeasured.
    Finished(usize, Result<GenerateStats, String>, Option<DecodeGpuEnergy>),
    Count(Result<usize, String>),
}

pub(crate) enum CheckpointOp {
    List,
    Save(SaveCheckpointRequest),
    Restore(RestoreCheckpointRequest),
    Verify(CheckpointSelectorDto),
    Unpin(CheckpointSelectorDto),
}

#[derive(serde::Serialize)]
#[serde(untagged)]
pub(crate) enum CheckpointReply {
    List { checkpoints: Vec<checkpoints::CheckpointSummaryDto> },
    Save(checkpoints::SaveCheckpointResponse),
    Restore(checkpoints::RestoreCheckpointResponse),
    Verify(checkpoints::VerifyCheckpointResponse),
    Unpin { unpinned: bool },
}

type CheckpointResult = Result<CheckpointReply, CheckpointError>;

pub(crate) struct Control {
    op: CheckpointOp,
    deadline: Instant,
    reply: mpsc::Sender<CheckpointResult>,
}

impl Control {
    fn execute(self, backend: &mut impl BatchInferenceBackend) {
        // Never start a queued mutation after its caller's deadline.
        if Instant::now() >= self.deadline {
            return;
        }
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| match self.op {
            CheckpointOp::List => backend.list_checkpoints()
                .map(|checkpoints| CheckpointReply::List { checkpoints }),
            CheckpointOp::Save(req) => backend.save_checkpoint(&req).map(CheckpointReply::Save),
            CheckpointOp::Restore(req) => backend.restore_checkpoint(&req).map(CheckpointReply::Restore),
            CheckpointOp::Verify(sel) => backend.verify_checkpoint(&sel).map(CheckpointReply::Verify),
            CheckpointOp::Unpin(sel) => backend.unpin_checkpoint(&sel)
                .map(|()| CheckpointReply::Unpin { unpinned: true }),
        }));
        // A panic drops the reply sender and wakes the caller with Busy.
        if let Ok(result) = result {
            let _ = self.reply.send(result);
        }
    }
}

pub(crate) enum Work {
    Generate(Arc<QueuedJob>),
    Checkpoint(Control),
}

/// A job waiting in the queue, with its slot. Whoever comes first takes both: the worker to run
/// the job, or its connection to give up on it, which frees the slot and the request's memory
/// even while the worker is busy with something else.
pub(crate) struct QueuedJob(Mutex<Option<(QueueSlot, BatchRequest)>>);

impl QueuedJob {
    /// The job, unless its client left. This releases the slot.
    pub(crate) fn take(&self) -> Option<BatchRequest> {
        let queued = self.0.lock().unwrap_or_else(|e| e.into_inner()).take();
        queued.map(|(_slot, job)| job)
    }
}

/// One pending queue entry, reserved before parsing and released on dequeue or when the client
/// disconnects.
/// Running jobs (including every lane of an active batch) no longer occupy it.
pub(crate) struct QueueSlot(Arc<RequestQueue>);

impl QueueSlot {
    pub fn enqueue(self, job: BatchRequest) -> bool {
        let sender = self.0.sender.clone();
        let place = job.queued.clone();
        let queued = Arc::new(QueuedJob(Mutex::new(Some((self, job)))));
        let _ = place.set(Arc::downgrade(&queued));
        if sender.send(Work::Generate(queued.clone())).is_err() {
            if let Some(job) = queued.take() {
                job.reject();
            }
            return false;
        }
        true
    }
}

impl Drop for QueueSlot {
    fn drop(&mut self) {
        self.0.available.fetch_add(1, Ordering::Relaxed);
    }
}

pub(crate) struct RequestQueue {
    available: AtomicUsize,
    sender: mpsc::Sender<Work>,
}

impl RequestQueue {
    pub fn new(capacity: usize) -> (Arc<Self>, mpsc::Receiver<Work>) {
        let (sender, receiver) = mpsc::channel();
        let queue = Self { available: AtomicUsize::new(capacity), sender };
        (Arc::new(queue), receiver)
    }

    pub(crate) fn checkpoint(&self, op: CheckpointOp) -> CheckpointResult {
        self.checkpoint_timeout(op, Duration::from_secs(60))
    }

    fn checkpoint_timeout(&self, op: CheckpointOp, timeout: Duration) -> CheckpointResult {
        let (reply, rx) = mpsc::channel();
        let control = Control { op, deadline: Instant::now() + timeout, reply };
        self.sender.send(Work::Checkpoint(control))
            .map_err(|_| CheckpointError::Busy("scheduler unavailable".into()))?;
        rx.recv_timeout(timeout).map_err(|err| CheckpointError::Busy(match err {
            mpsc::RecvTimeoutError::Disconnected => "scheduler disconnected".into(),
            mpsc::RecvTimeoutError::Timeout => "checkpoint timed out; outcome unknown".into(),
        }))?
    }

    pub fn try_reserve(self: &Arc<Self>) -> Option<QueueSlot> {
        self.available
            .try_update(Ordering::Relaxed, Ordering::Relaxed, |n| n.checked_sub(1))
            .ok()
            .map(|_| QueueSlot(self.clone()))
    }
}

#[derive(Clone, Copy)]
struct EnergyStart {
    at: Instant,
    millijoules: Option<u64>,
    stamp: OverlapStamp,
}

/// Shared per-request timing anchors. The worker writes each anchor at most once, `finished`
/// when the last choice ends
/// (`queued` is set when the job is created); the connection thread reads them
/// once the response completes to build structured stage telemetry.
#[derive(Default)]
pub(crate) struct RequestStamps {
    pub(crate) queued: OnceLock<Instant>,
    admitted: OnceLock<Instant>,
    first_output: OnceLock<Instant>,
    finished: OnceLock<Instant>,
}

impl RequestStamps {
    /// Creates the anchors with `queued` stamped at job creation.
    fn queued_now() -> Arc<Self> {
        let stamps = Arc::new(Self::default());
        let _ = stamps.queued.set(Instant::now());
        stamps
    }

    fn span(&self, a: &OnceLock<Instant>, b: &OnceLock<Instant>) -> f64 {
        match (a.get(), b.get()) {
            (Some(a), Some(b)) => b.saturating_duration_since(*a).as_secs_f64() * 1000.0,
            _ => 0.0,
        }
    }

    /// Stage breakdown known to the worker. `parse_ms` and a final `total_ms`
    /// are filled in by the connection thread, which owns those timestamps.
    pub(crate) fn stages(&self) -> RequestTimings {
        RequestTimings {
            parse_ms: 0.0,
            queue_ms: self.span(&self.queued, &self.admitted),
            ttft_ms: self.span(&self.queued, &self.first_output),
            decode_ms: self.span(&self.first_output, &self.finished),
            total_ms: self.span(&self.queued, &self.finished),
        }
    }
}

/// What the watchers of `bare xray` know about one choice.
#[derive(Clone, Default)]
struct ChoiceXray {
    /// Prompt and cached tokens from `StreamEvent::Start`.
    prompt: (usize, usize),
    /// Prompt tokens that no `Prefill` event covered yet.
    unread: usize,
    announced: bool,
    ended: bool,
    /// The backend sends the provenance of this reply.
    traced: bool,
    /// Rounds made from plain text.
    plain: u64,
}

struct RequestXray {
    id: u64,
    choices: Vec<Mutex<ChoiceXray>>,
}

/// One HTTP request. A batch backend can interleave events from several requests
/// and from the choices within each request.
pub struct BatchRequest {
    monitor: Option<Arc<MonitoredRequest>>,
    pub params: GenerateParams,
    pub choices: usize,
    pub count_only: bool,
    pub wire: Option<WireChat>,
    /// Canonical model / adapter ID from `resolve_requested_model`, set by the scheduler
    /// before `run_batch`. Every job in a batch shares it unless the backend
    /// `supports_heterogeneous_models`; each response echoes its own job's value.
    pub resolved_model: Option<String>,
    sender: mpsc::Sender<ServerChunk>,
    metrics: Arc<ServerMetrics>,
    xray: RequestXray,
    /// First output instant and energy counter, one slot per choice.
    energy_starts: Vec<OnceLock<EnergyStart>>,
    cancelled: Arc<AtomicBool>,
    /// Shared with the connection so its response echoes this job's resolved model.
    echo: Arc<OnceLock<String>>,
    /// Shared stage-timing anchors, written by the worker and read by the connection.
    stamps: Arc<RequestStamps>,
    /// Dropped with the job, which ends its share of the activity metrics.
    alive: Arc<()>,
    /// Choices that have not finished yet.
    unfinished: AtomicUsize,
    /// Where the job waits, so that its connection can take it off the queue. Weak, because the
    /// job is stored in there.
    queued: Arc<OnceLock<Weak<QueuedJob>>>,
}

impl BatchRequest {
    pub(crate) fn channel(
        mut params: GenerateParams,
        choices: usize,
        count_only: bool,
        metrics: Arc<ServerMetrics>,
    ) -> (Self, ConnectionEvents) {
        // Choice zero already has the metadata the backend needs. Normalize it at
        // admission so the scheduler can borrow this request instead of cloning it.
        params.choice_index = 0;
        params.choice_count = choices;
        let (sender, receiver) = mpsc::channel();
        let cancelled = Arc::new(AtomicBool::new(false));
        let echo = Arc::new(OnceLock::new());
        let stamps = RequestStamps::queued_now();
        let queued = Arc::new(OnceLock::new());
        let monitor = (!count_only)
            .then(|| Arc::new(metrics.monitor.request(choices, cancelled.clone())));
        let response = ConnectionEvents {
            receiver,
            monitor: monitor.as_ref().map(Arc::downgrade).unwrap_or_default(),
            cancelled: cancelled.clone(),
            echo: echo.clone(),
            stamps: stamps.clone(),
            queued: queued.clone(),
        };
        (
            Self {
                monitor,
                params,
                choices,
                count_only,
                wire: None,
                resolved_model: None,
                sender,
                xray: RequestXray {
                    id: metrics.xray.next_request_id(),
                    choices: vec![(); if count_only { 0 } else { choices }]
                        .into_iter()
                        .map(|()| Mutex::default())
                        .collect(),
                },
                metrics,
                energy_starts: (0..choices).map(|_| OnceLock::new()).collect(),
                cancelled,
                echo,
                stamps,
                alive: Arc::new(()),
                unfinished: AtomicUsize::new(choices),
                queued,
            },
            response,
        )
    }

    /// Stamps scheduler admission (queue wait ends here).
    pub(crate) fn mark_admitted(&self) {
        let _ = self.stamps.admitted.set(Instant::now());
    }

    pub fn is_cancelled(&self) -> bool {
        self.cancelled.load(Ordering::Relaxed)
    }

    /// Call before dispatching any choices if the backend starts them in waves.
    pub fn defer_choices(&self) {
        if let Some(monitor) = &self.monitor {
            monitor.defer_choices();
        }
    }

    /// Claims a deferred choice before any work begins, unless the client left.
    pub fn dispatch_choice(&self, index: usize) -> bool {
        self.monitor
            .as_ref()
            .map_or_else(|| !self.is_cancelled(), |monitor| monitor.dispatch_choice(index))
    }

    /// Records the scheduler-resolved model for this job and its connection's echo.
    fn set_resolved_model(&mut self, model: String) {
        let _ = self.echo.set(model.clone());
        self.resolved_model = Some(model);
    }

    /// Borrow the normalized first choice, or clone only when choice metadata
    /// (including the per-choice seed) has to change.
    pub fn choice_params_cow(&self, index: usize) -> Cow<'_, GenerateParams> {
        if index == 0
            && self.params.choice_index == 0
            && self.params.choice_count == self.choices
        {
            return Cow::Borrowed(&self.params);
        }
        let mut params = self.params.clone();
        params.seed = params.seed.map(|seed| seed.wrapping_add(index as u64));
        params.choice_index = index;
        params.choice_count = self.choices;
        Cow::Owned(params)
    }

    pub fn choice_params(&self, index: usize) -> GenerateParams {
        self.choice_params_cow(index).into_owned()
    }

    /// Returns false when the connection stopped receiving events.
    pub fn event(&self, index: usize, event: StreamEvent) -> bool {
        if matches!(event, StreamEvent::Start { .. }) || self.metrics.xray.has_watchers() {
            self.show_xray(index, &event);
        }
        match event {
            StreamEvent::XrayDraft { .. } | StreamEvent::XrayRound { .. } => {
                return !self.is_cancelled();
            }
            StreamEvent::OutputTokens(tokens) => {
                if tokens > 0 {
                    self.note_first_output(index);
                }
                if let Some(monitor) = &self.monitor {
                    monitor.output(index, Some(tokens));
                }
                return !self.is_cancelled();
            }
            StreamEvent::PrefillTokens(tokens) => {
                if let Some(monitor) = &self.monitor {
                    monitor.prefill(tokens);
                }
                return !self.is_cancelled();
            }
            StreamEvent::Start { prompt_tokens, cached_tokens } => {
                if let Some(monitor) = &self.monitor {
                    monitor.prompt(index, prompt_tokens, cached_tokens);
                }
            }
            _ => {}
        }
        let output_delta = match &event {
            StreamEvent::Content(text) | StreamEvent::Reasoning(text) => !text.is_empty(),
            StreamEvent::ToolCall { .. } => true,
            _ => false,
        };
        if output_delta {
            self.note_first_output(index);
            if let Some(monitor) = &self.monitor {
                monitor.output(index, None);
            }
        }
        !self.is_cancelled() && self.sender.send(ServerChunk::Event(index, event)).is_ok()
    }

    /// Publishes what an event means to the watchers of `bare xray`.
    fn show_xray(&self, index: usize, event: &StreamEvent) {
        let Some(choice) = self.xray.choices.get(index) else { return };
        let mut choice = choice.lock().unwrap_or_else(|e| e.into_inner());
        if let StreamEvent::Start { prompt_tokens, cached_tokens } = event {
            choice.prompt = (*prompt_tokens, *cached_tokens);
            choice.unread = prompt_tokens.saturating_sub(*cached_tokens);
        }
        let hub = &self.metrics.xray;
        if choice.ended || !hub.has_watchers() {
            return;
        }
        let (request_id, lane, ts_ms) = (self.xray.id, index, self.metrics.monitor.now_ms());
        // Also tells a watcher that came late what it is looking at.
        if !std::mem::replace(&mut choice.announced, true) {
            hub.publish(XrayEvent::RequestStart {
                request_id,
                lane,
                model: self.resolved_model.clone().unwrap_or_default(),
                prompt_tokens: choice.prompt.0,
                cached_tokens: choice.prompt.1,
                ts_ms,
            });
        }
        // Some backends do not report the last chunk. The first output shows that it is done.
        if !matches!(
            event,
            StreamEvent::Start { .. }
                | StreamEvent::PrefillTokens(_)
                | StreamEvent::OutputTokens(_)
                | StreamEvent::ReasoningTokens(_)
        ) && choice.unread > 0
        {
            let tokens = std::mem::take(&mut choice.unread);
            hub.publish(XrayEvent::Prefill { request_id, lane, tokens, ts_ms });
        }
        let gpu_power_mw = || self.metrics.monitor.gpu_power_mw();
        let (text, channel) = match event {
            StreamEvent::PrefillTokens(tokens) => {
                choice.unread = choice.unread.saturating_sub(*tokens);
                return hub.publish(XrayEvent::Prefill { request_id, lane, tokens: *tokens, ts_ms });
            }
            StreamEvent::XrayDraft { round, source, tokens } => {
                choice.traced = true;
                return hub.publish(XrayEvent::Draft {
                    request_id,
                    lane,
                    round: *round,
                    source: *source,
                    tokens: tokens.clone(),
                    ts_ms,
                });
            }
            StreamEvent::XrayRound { round, tokens, proposed, rejected_text, round_ms } => {
                choice.traced = true;
                return hub.publish(XrayEvent::Round {
                    request_id,
                    lane,
                    round: *round,
                    tokens: tokens.clone(),
                    proposed: *proposed,
                    rejected_text: rejected_text.clone(),
                    round_ms: *round_ms,
                    gpu_power_mw: gpu_power_mw(),
                    ts_ms,
                });
            }
            StreamEvent::Content(text) => (text.clone(), TokenChannel::Content),
            StreamEvent::Reasoning(text) => (text.clone(), TokenChannel::Reasoning),
            StreamEvent::ToolCall { name, arguments, .. } => {
                (format!("{name}({arguments})"), TokenChannel::ToolCall)
            }
            StreamEvent::Start { .. } | StreamEvent::OutputTokens(_) | StreamEvent::ReasoningTokens(_) => return,
        };
        // Without a drafter all text is the target's own.
        if text.is_empty() || choice.traced || hub.traced() {
            return;
        }
        hub.publish(XrayEvent::Round {
            request_id,
            lane,
            round: choice.plain,
            tokens: vec![XrayToken { text, source: TokenSource::Target, channel }],
            proposed: 0,
            rejected_text: None,
            round_ms: None,
            gpu_power_mw: gpu_power_mw(),
            ts_ms,
        });
        choice.plain += 1;
    }

    /// Tells the watchers of `bare xray` that a choice is over. `None` if it was cancelled.
    fn end_xray(&self, index: usize, result: Option<&Result<GenerateStats, String>>) {
        let Some(choice) = self.xray.choices.get(index) else { return };
        let mut choice = choice.lock().unwrap_or_else(|e| e.into_inner());
        if std::mem::replace(&mut choice.ended, true) || !choice.announced {
            return;
        }
        let stats = result.and_then(|result| result.as_ref().ok());
        let finish_reason = match (result, stats) {
            (None, _) => "cancelled",
            (Some(Err(_)), _) if self.is_cancelled() => "cancelled",
            (_, None) => "error",
            (_, Some(stats)) if stats.finish_reason.is_empty() => "stop",
            (_, Some(stats)) => &stats.finish_reason,
        };
        let finite = |value: Option<f64>| value.filter(|value| value.is_finite());
        self.metrics.xray.publish(XrayEvent::RequestEnd {
            request_id: self.xray.id,
            lane: index,
            finish_reason: finish_reason.to_owned(),
            completion_tokens: stats.map_or(0, |stats| stats.completion_tokens),
            decode_tok_s: finite(stats.and_then(|stats| stats.decode_tok_s)),
            accepted_per_round: finite(stats.and_then(|stats| stats.accepted_per_round)),
            accept_rate_pct: finite(stats.and_then(|stats| stats.accept_rate_pct)),
            ts_ms: self.metrics.monitor.now_ms(),
        });
    }

    /// Opens `[t_first_output, t_finish]` on the first generated token of a solo choice.
    fn note_first_output(&self, index: usize) {
        let _ = self.stamps.first_output.set(Instant::now());
        if self.choices != 1 || self.count_only {
            return;
        }
        let Some(slot) = self.energy_starts.get(index) else {
            return;
        };
        if slot.get().is_some() {
            return;
        }
        let stamp = self.metrics.generations.stamp();
        // Another job is already in this batch, or this request is outside `run`.
        if stamp.active != 1 {
            return;
        }
        let sample = self.metrics.sample_energy();
        let _ = slot.set(EnergyStart {
            at: sample.as_ref().map(|sample| sample.at).unwrap_or_else(Instant::now),
            millijoules: sample.and_then(|sample| sample.millijoules),
            stamp,
        });
    }

    /// Joules strictly across decode. Token 0 is the prefill token emitted at `t0`.
    fn decode_energy(
        &self,
        index: usize,
        result: &Result<GenerateStats, String>,
    ) -> Option<DecodeGpuEnergy> {
        if self.choices != 1 || self.count_only {
            return None;
        }
        let start = self.energy_starts.get(index)?.get().copied()?;
        if self.metrics.generations.overlapped(start.stamp) {
            return None;
        }
        let stats = result.as_ref().ok()?;
        if stats.completion_tokens <= 1 {
            return None;
        }
        let end = self.metrics.sample_energy();
        let t1 = end.map(|sample| sample.at).unwrap_or_else(Instant::now);
        let dt = t1.checked_duration_since(start.at)?.as_secs_f64();
        if dt <= 0.0 {
            return None;
        }
        let end_mj = end.and_then(|sample| sample.millijoules);
        let (joules, method) = if let (Some(start_mj), Some(end_mj)) = (start.millijoules, end_mj) {
            let delta_mj = end_mj.checked_sub(start_mj)?;
            if delta_mj == 0 {
                return None;
            }
            let method = end.map(|sample| sample.method).unwrap_or(NVML_INTEGRATED);
            if method != NVML_INTEGRATED {
                return None;
            }
            (delta_mj as f64 / 1000.0, method)
        } else {
            let joules = self.metrics.integrate_energy(start.at, t1)?;
            if !joules.is_finite() || joules <= 0.0 {
                return None;
            }
            (joules, NVML_TRAPEZOIDAL)
        };
        let watts = joules / dt;
        let tok_per_j = (stats.completion_tokens - 1) as f64 / joules;
        if !watts.is_finite() || watts <= 0.0 || !tok_per_j.is_finite() || tok_per_j <= 0.0 {
            return None;
        }
        Some(DecodeGpuEnergy {
            decode_gpu_joules: joules,
            decode_gpu_watts: watts,
            gpu_tok_per_j: tok_per_j,
            method,
        })
    }

    pub fn finish(&self, index: usize, result: Result<GenerateStats, String>) -> bool {
        // An error ends the whole request.
        if self.unfinished.fetch_sub(1, Ordering::Relaxed) == 1 || result.is_err() {
            let _ = self.stamps.finished.set(Instant::now());
        }
        self.metrics.record(&result);
        self.finish_telemetry(index, &result);
        let energy = self.decode_energy(index, &result);
        self.sender
            .send(ServerChunk::Finished(index, result, energy))
            .is_ok()
    }

    pub fn record_post_turn_spill(&self, spilled: bool) {
        if spilled {
            self.metrics.record_ssd_spill();
        }
    }

    /// Records a lane's completion independently of when its HTTP result is sent.
    pub fn finish_telemetry(&self, index: usize, result: &Result<GenerateStats, String>) {
        self.end_xray(index, Some(result));
        if let Some(monitor) = &self.monitor {
            monitor.finish(index, result);
        }
    }

    pub fn finish_count(&self, result: Result<usize, String>) {
        let _ = self.sender.send(ServerChunk::Count(result));
    }

    pub(crate) fn reject(&self) {
        if let Some(monitor) = &self.monitor {
            monitor.reject();
        }
    }

    /// A disconnected lane has stopped. No response or Prometheus completion is due.
    pub fn cancel_choice(&self, index: usize) {
        self.end_xray(index, None);
        if let Some(monitor) = &self.monitor {
            monitor.cancel(index);
        }
    }
}

impl Drop for BatchRequest {
    fn drop(&mut self) {
        for index in 0..self.xray.choices.len() {
            self.end_xray(index, None);
        }
        // Finalize telemetry before closing the response channel on an unwind.
        if let Some(monitor) = &self.monitor {
            monitor.abandon();
        }
    }
}

pub(crate) struct ConnectionEvents {
    pub receiver: mpsc::Receiver<ServerChunk>,
    monitor: Weak<MonitoredRequest>,
    cancelled: Arc<AtomicBool>,
    echo: Arc<OnceLock<String>>,
    stamps: Arc<RequestStamps>,
    queued: Arc<OnceLock<Weak<QueuedJob>>>,
}

impl ConnectionEvents {
    /// The `"model"` this connection's response echoes: its own job's scheduler-resolved
    /// model once the worker admitted it, else `fallback` (the connection's pre-flight
    /// resolution, e.g. for refusal-guard replies that never reach the worker).
    pub(crate) fn echo<'a>(&'a self, fallback: &'a str) -> ModelEcho<'a> {
        ModelEcho { resolved: &self.echo, fallback }
    }

    /// Shared timing anchors for this job's stage telemetry.
    pub(crate) fn stamps(&self) -> Arc<RequestStamps> {
        Arc::clone(&self.stamps)
    }
}

/// Lazily read response `"model"`: read when a chunk is formatted, which is always after
/// the scheduler resolved the job (events only flow once the job is admitted).
#[derive(Clone, Copy)]
pub(crate) struct ModelEcho<'a> {
    resolved: &'a OnceLock<String>,
    fallback: &'a str,
}

impl ModelEcho<'_> {
    pub(crate) fn get(&self) -> &str {
        self.resolved.get().map_or(self.fallback, String::as_str)
    }
}

impl Drop for ConnectionEvents {
    fn drop(&mut self) {
        self.cancelled.store(true, Ordering::Relaxed);
        if let Some(monitor) = self.monitor.upgrade() {
            monitor.disconnect();
        }
        // If the job is still waiting, drop it and free its queue slot now.
        drop(self.queued.get().and_then(Weak::upgrade).and_then(|queued| queued.take()));
    }
}

pub trait BatchInferenceBackend {
    /// Saves the live conversation as a durable checkpoint. Checkpoint methods are optional:
    /// backends without checkpoint storage keep the `Unsupported` defaults.
    fn save_checkpoint(
        &mut self,
        _req: &checkpoints::SaveCheckpointRequest,
    ) -> Result<checkpoints::SaveCheckpointResponse, checkpoints::CheckpointError> {
        Err(checkpoints::CheckpointError::Unsupported)
    }

    /// Restores a checkpoint into the live conversation.
    fn restore_checkpoint(
        &mut self,
        _req: &checkpoints::RestoreCheckpointRequest,
    ) -> Result<checkpoints::RestoreCheckpointResponse, checkpoints::CheckpointError> {
        Err(checkpoints::CheckpointError::Unsupported)
    }

    fn list_checkpoints(
        &self,
    ) -> Result<Vec<checkpoints::CheckpointSummaryDto>, checkpoints::CheckpointError> {
        Err(checkpoints::CheckpointError::Unsupported)
    }

    /// Checks a checkpoint's integrity without restoring it.
    fn verify_checkpoint(
        &self,
        _selector: &checkpoints::CheckpointSelectorDto,
    ) -> Result<checkpoints::VerifyCheckpointResponse, checkpoints::CheckpointError> {
        Err(checkpoints::CheckpointError::Unsupported)
    }

    /// Makes a checkpoint eligible for eviction again.
    fn unpin_checkpoint(
        &mut self,
        _selector: &checkpoints::CheckpointSelectorDto,
    ) -> Result<(), checkpoints::CheckpointError> {
        Err(checkpoints::CheckpointError::Unsupported)
    }

    fn solospec_loaded(&self) -> bool { false }
    fn max_seq_len(&self) -> Option<usize> { None }
    fn strict_text_api() -> bool where Self: Sized { false }
    /// See `InferenceBackend::supports_tools`.
    fn supports_tools() -> bool where Self: Sized { true }
    fn default_reasoning_effort() -> Option<f32> where Self: Sized { None }
    fn model_id(&self) -> &str;
    fn listed_models(&self) -> Vec<crate::ServedModelInfo> {
        vec![crate::ServedModelInfo {
            id: self.model_id().to_owned(),
            root: None,
            parent: None,
        }]
    }
    /// See `InferenceBackend::resolve_requested_model`; the scheduler calls it for every job
    /// and only batches jobs that resolve to the same ID unless `supports_heterogeneous_models`
    /// returns `true`.
    fn resolve_requested_model(&self, requested: Option<&str>) -> Result<String, String> {
        crate::resolve_from_catalog(&self.listed_models(), self.model_id(), requested)
    }
    /// When `true`, `run_batch` accepts jobs resolved to different model/LoRA IDs in one batch.
    fn supports_heterogeneous_models(&self) -> bool {
        false
    }
    fn max_batch_size(&self) -> usize;
    fn worker_start(&mut self) {}
    /// Current CUDA VMM demand-paged KV memory accounting, if the backend uses VMM.
    fn vmm_stats(&self) -> Option<crate::metrics::VmmMetricsSnapshot> {
        None
    }
    fn set_prefill_counter(&mut self, _counter: Arc<AtomicU64>) {}
    /// See `InferenceBackend::set_xray_active`.
    fn set_xray_active(&mut self, _active: Arc<AtomicUsize>) {}
    /// See `InferenceBackend::reports_xray`.
    fn reports_xray(&self) -> bool {
        false
    }
    fn multimodal_rejection(&self) -> Option<&'static str> {
        None
    }
    fn uses_ordered_chat(&self) -> bool {
        false
    }

    /// Connection-side validation, before SSE headers, refusal handling or GPU work.
    fn request_validator(&self) -> crate::RequestValidator {
        crate::text_prompt_validator()
    }

    fn count_tokens_validator(&self) -> Option<crate::RequestValidator> {
        None
    }

    fn validate_response_format(format: &ResponseFormat) -> Result<(), String>
    where
        Self: Sized,
    {
        if format.is_structured() {
            Err("structured output is unavailable on this backend".into())
        } else {
            Ok(())
        }
    }

    fn run_batch(&mut self, jobs: Vec<BatchRequest>);

    /// `run_batch` for a backend that can start further jobs while others still run. `next`
    /// waits up to the given time for one; ask only when it can start at once. Drop each job
    /// when it is done.
    fn run_batch_joinable(
        &mut self,
        jobs: Vec<BatchRequest>,
        _next: &mut dyn FnMut(&Self, Duration) -> Option<BatchRequest>,
    ) where
        Self: Sized,
    {
        self.run_batch(jobs);
    }
}

impl<B: InferenceBackend> BatchInferenceBackend for B {
    fn save_checkpoint(
        &mut self,
        req: &checkpoints::SaveCheckpointRequest,
    ) -> Result<checkpoints::SaveCheckpointResponse, checkpoints::CheckpointError> {
        InferenceBackend::save_checkpoint(self, req)
    }

    fn restore_checkpoint(
        &mut self,
        req: &checkpoints::RestoreCheckpointRequest,
    ) -> Result<checkpoints::RestoreCheckpointResponse, checkpoints::CheckpointError> {
        InferenceBackend::restore_checkpoint(self, req)
    }

    fn list_checkpoints(
        &self,
    ) -> Result<Vec<checkpoints::CheckpointSummaryDto>, checkpoints::CheckpointError> {
        InferenceBackend::list_checkpoints(self)
    }

    fn verify_checkpoint(
        &self,
        selector: &checkpoints::CheckpointSelectorDto,
    ) -> Result<checkpoints::VerifyCheckpointResponse, checkpoints::CheckpointError> {
        InferenceBackend::verify_checkpoint(self, selector)
    }

    fn unpin_checkpoint(
        &mut self,
        selector: &checkpoints::CheckpointSelectorDto,
    ) -> Result<(), checkpoints::CheckpointError> {
        InferenceBackend::unpin_checkpoint(self, selector)
    }

    fn solospec_loaded(&self) -> bool { InferenceBackend::solospec_loaded(self) }
    fn max_seq_len(&self) -> Option<usize> { InferenceBackend::max_seq_len(self) }
    fn strict_text_api() -> bool { B::strict_text_api() }
    fn supports_tools() -> bool { B::supports_tools() }
    fn default_reasoning_effort() -> Option<f32> { B::default_reasoning_effort() }
    fn request_validator(&self) -> crate::RequestValidator {
        InferenceBackend::request_validator(self)
    }
    fn count_tokens_validator(&self) -> Option<crate::RequestValidator> {
        InferenceBackend::count_tokens_validator(self)
    }
    fn model_id(&self) -> &str {
        InferenceBackend::model_id(self)
    }
    fn listed_models(&self) -> Vec<crate::ServedModelInfo> {
        InferenceBackend::listed_models(self)
    }
    fn resolve_requested_model(&self, requested: Option<&str>) -> Result<String, String> {
        InferenceBackend::resolve_requested_model(self, requested)
    }
    fn max_batch_size(&self) -> usize {
        1
    }
    fn validate_response_format(format: &ResponseFormat) -> Result<(), String> {
        B::validate_response_format(format)
    }

    fn worker_start(&mut self) {
        InferenceBackend::worker_start(self);
    }

    fn vmm_stats(&self) -> Option<crate::metrics::VmmMetricsSnapshot> {
        InferenceBackend::vmm_stats(self)
    }

    fn set_prefill_counter(&mut self, counter: Arc<AtomicU64>) {
        InferenceBackend::set_prefill_counter(self, counter);
    }

    fn set_xray_active(&mut self, active: Arc<AtomicUsize>) {
        InferenceBackend::set_xray_active(self, active);
    }

    fn reports_xray(&self) -> bool {
        InferenceBackend::reports_xray(self)
    }

    fn multimodal_rejection(&self) -> Option<&'static str> {
        InferenceBackend::multimodal_rejection(self)
    }

    fn uses_ordered_chat(&self) -> bool {
        InferenceBackend::uses_ordered_chat(self)
    }

    fn run_batch(&mut self, jobs: Vec<BatchRequest>) {
        for job in jobs {
            if job.count_only {
                job.finish_count(self.count_wire_tokens(&job.params, job.wire.as_ref()));
                continue;
            }
            for index in 0..job.choices {
                if job.is_cancelled() {
                    break;
                }
                let params = job.choice_params_cow(index);
                let result = if job.wire.is_some() {
                    self.generate_wire_stream(
                        &params,
                        job.wire.as_ref(),
                        &mut |event| job.event(index, event),
                    )
                } else {
                    self.generate_cancellable(
                        &params,
                        &|| job.is_cancelled(),
                        &mut |event| job.event(index, event),
                    )
                };
                let failed = result.is_err();
                let delivered = job.finish(index, result);
                if !failed {
                    job.record_post_turn_spill(self.after_turn());
                }
                if !delivered || failed {
                    break;
                }
            }
        }
    }
}

/// Resolves a job's requested model with the backend. Unknown models fail the job with
/// the backend's `model_not_found:` error (HTTP 404 on the connection) and yield `None`.
fn admit(backend: &impl BatchInferenceBackend, mut job: BatchRequest) -> Option<(String, BatchRequest)> {
    if job.is_cancelled() {
        return None;
    }
    job.mark_admitted();
    match backend.resolve_requested_model(job.params.requested_model.as_deref()) {
        Ok(model) => {
            job.set_resolved_model(model.clone());
            Some((model, job))
        }
        Err(e) => {
            if job.count_only {
                job.finish_count(Err(e));
            } else {
                job.finish(0, Err(e));
            }
            None
        }
    }
}

/// Jobs taken off the channel that resolved to a different model than the batch being
/// formed. They keep their arrival order and are served before newer channel jobs.
#[derive(Default)]
struct Pending {
    // A control is a FIFO barrier. Drain older deferred jobs, but do not
    // batch or join anything from the channel until it has executed.
    control: Option<Control>,
    jobs: VecDeque<(String, BatchRequest)>,
}

impl Pending {
    /// `None` for a checkpoint operation, `Some(None)` for a job whose client left.
    fn generation(&mut self, work: Work) -> Option<Option<BatchRequest>> {
        match work {
            Work::Generate(queued) => Some(queued.take()),
            Work::Checkpoint(control) => {
                self.control = Some(control);
                None
            }
        }
    }

    /// Moves queued jobs for `model` (any model when `mixed`) into `batch` (up to
    /// `capacity`) in arrival order, dropping cancelled ones.
    fn take_matching(&mut self, model: &str, mixed: bool, batch: &mut Vec<BatchRequest>, capacity: usize) {
        let mut i = 0;
        while batch.len() < capacity && i < self.jobs.len() {
            if self.jobs[i].1.is_cancelled() {
                self.jobs.remove(i);
            } else if mixed || self.jobs[i].0 == model {
                batch.push(self.jobs.remove(i).unwrap().1);
            } else {
                i += 1;
            }
        }
    }
}

/// Selects the next batch: the head-of-line job (oldest deferred job, else the next one
/// on the channel) plus up to `capacity - 1` later jobs. A homogeneous backend only gets
/// jobs that resolved to the same model / adapter (mismatched jobs are deferred, so a
/// multi-lane step never mixes adapters); a backend that `supports_heterogeneous_models`
/// gets the waiting jobs in plain FIFO order whatever each one resolved to.
fn next_batch(
    backend: &mut impl BatchInferenceBackend,
    rx: &mpsc::Receiver<Work>,
    pending: &mut Pending,
) -> Option<Option<(String, Vec<BatchRequest>)>> {
    let head = match pending.jobs.pop_front() {
        Some(head) => Some(head),
        None => {
            let work = match pending.control.take() {
                Some(control) => Work::Checkpoint(control),
                None => rx.recv().ok()?,
            };
            match work {
                Work::Generate(queued) => queued.take().and_then(|job| admit(backend, job)),
                Work::Checkpoint(control) => {
                    control.execute(backend);
                    return Some(None);
                }
            }
        }
    };
    let Some((model, head)) = head.filter(|(_, job)| !job.is_cancelled()) else {
        return Some(None);
    };
    let capacity = backend.max_batch_size().max(1);
    let mixed = backend.supports_heterogeneous_models();
    let mut jobs = Vec::with_capacity(capacity);
    jobs.push(head);
    pending.take_matching(&model, mixed, &mut jobs, capacity);
    // Bound how many mismatched jobs are pulled off the channel ahead of their turn, so
    // the channel's `max_queue` back-pressure still applies.
    let offer = |next: BatchRequest, jobs: &mut Vec<BatchRequest>, pending: &mut Pending| {
        if let Some((m, job)) = admit(backend, next) {
            if mixed || m == model {
                jobs.push(job);
            } else {
                pending.jobs.push_back((m, job));
            }
        }
    };
    if capacity > 1 {
        let deadline = std::time::Instant::now() + Duration::from_millis(2);
        while pending.control.is_none() && jobs.len() < capacity && pending.jobs.len() < capacity {
            let Some(rem) = deadline.checked_duration_since(std::time::Instant::now()) else {
                break;
            };
            match rx.recv_timeout(rem) {
                Ok(work) => {
                    let Some(next) = pending.generation(work) else { break };
                    if let Some(next) = next {
                        offer(next, &mut jobs, pending);
                    }
                }
                Err(_) => break,
            }
        }
        while pending.control.is_none() && jobs.len() < capacity && pending.jobs.len() < capacity {
            let Ok(work) = rx.try_recv() else { break };
            let Some(next) = pending.generation(work) else { break };
            if let Some(next) = next {
                offer(next, &mut jobs, pending);
            }
        }
    }
    Some(Some((model, jobs)))
}

/// The next job that may join a running batch for `model`. None joins past deferred jobs.
fn next_joining<B: BatchInferenceBackend>(
    backend: &B,
    rx: &mpsc::Receiver<Work>,
    pending: &mut Pending,
    model: &str,
    wait: Duration,
) -> Option<BatchRequest> {
    let next = if pending.control.is_none() && pending.jobs.is_empty() {
        rx.recv_timeout(wait)
    } else {
        Err(mpsc::RecvTimeoutError::Disconnected)
    };
    match next {
        Ok(work) => {
            let (m, job) = admit(backend, pending.generation(work)??)?;
            if backend.supports_heterogeneous_models() || m == model {
                return Some(job);
            }
            pending.jobs.push_back((m, job));
        }
        Err(mpsc::RecvTimeoutError::Timeout) => {}
        // Callers poll, so take the time all the same.
        Err(mpsc::RecvTimeoutError::Disconnected) => std::thread::sleep(wait),
    }
    None
}

fn publish_vmm_stats(backend: &impl BatchInferenceBackend, metrics: &ServerMetrics) {
    if let Some(snap) = backend.vmm_stats() {
        metrics.set_vmm_stats(snap);
    }
}

pub(crate) fn run<B: BatchInferenceBackend>(
    mut backend: B,
    rx: mpsc::Receiver<Work>,
    metrics: &ServerMetrics,
) {
    let _ = crate::affinity::pin_current_thread_to_p_cores();
    backend.worker_start();
    publish_vmm_stats(&backend, metrics);
    let mut pending = Pending::default();
    while let Some(batch) = next_batch(&mut backend, &rx, &mut pending) {
        let Some((model, jobs)) = batch else {
            // Checkpoint ops (save / restore / unpin / verify / list) land here.
            publish_vmm_stats(&backend, metrics);
            continue;
        };
        // The whole batch shares one GPU clock. Solo jobs stay at active == 1.
        let start = |job: &BatchRequest| {
            let guards = (metrics.active(1), metrics.generations.enter_many(1));
            if let Some(monitor) = &job.monitor {
                monitor.activate();
            }
            (Arc::downgrade(&job.alive), guards)
        };
        let mut running: Vec<_> = jobs.iter().map(start).collect();
        let mut next = |backend: &B, wait: Duration| {
            running.retain(|(job, _)| job.strong_count() > 0);
            let job = next_joining(backend, &rx, &mut pending, &model, wait)?;
            running.push(start(&job));
            Some(job)
        };
        // A panicking backend must not take the worker down with it: the unwind drops
        // the in-flight jobs (closing their channels, so each waiting connection answers
        // 500) and the loop keeps serving later requests.
        let outcome =
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                backend.run_batch_joinable(jobs, &mut next)
            }));
        if let Err(payload) = outcome {
            let reason = payload
                .downcast_ref::<&str>()
                .copied()
                .or_else(|| payload.downcast_ref::<String>().map(String::as_str))
                .unwrap_or("non-string panic payload");
            eprintln!("bare-server: inference backend panicked ({reason}); failed the in-flight batch and kept the worker running");
        }
        publish_vmm_stats(&backend, metrics);
    }
}

/// Receives on the connection thread, periodically checking for a disconnected
/// peer even when the scheduler is busy with another request.
pub(crate) fn receive(stream: &TcpStream, rx: &mpsc::Receiver<ServerChunk>) -> Option<ServerChunk> {
    loop {
        if crate::client_disconnected(stream) {
            return None;
        }
        match rx.recv_timeout(Duration::from_millis(25)) {
            Ok(event) => return Some(event),
            Err(mpsc::RecvTimeoutError::Disconnected) => return None,
            Err(mpsc::RecvTimeoutError::Timeout) => {}
        }
    }
}

/// Lets the wire encoders preserve their per-choice callbacks. This adapter lives
/// entirely on the connection thread and never calls into an inference backend.
pub(crate) struct ResponseEvents<'a> {
    pub rx: &'a mpsc::Receiver<ServerChunk>,
    /// A chunk already taken off `rx` (to learn the job's resolved model before writing
    /// anything); replayed before reading the channel.
    first: std::cell::Cell<Option<ServerChunk>>,
}

impl<'a> ResponseEvents<'a> {
    pub(crate) fn new(rx: &'a mpsc::Receiver<ServerChunk>) -> Self {
        Self { rx, first: std::cell::Cell::new(None) }
    }

    pub(crate) fn with_first(rx: &'a mpsc::Receiver<ServerChunk>, first: Option<ServerChunk>) -> Self {
        Self { rx, first: std::cell::Cell::new(first) }
    }

    pub(crate) fn choice(
        &self,
        stream: &mut TcpStream,
        mut event: impl FnMut(&mut TcpStream, StreamEvent) -> bool,
    ) -> Result<(GenerateStats, Option<DecodeGpuEnergy>), String> {
        loop {
            let next = match self.first.take() {
                Some(chunk) => Some(chunk),
                None => receive(stream, self.rx),
            };
            match next {
                Some(ServerChunk::Event(_, chunk)) => {
                    if !event(stream, chunk) {
                        break;
                    }
                }
                Some(ServerChunk::Finished(_, result, energy)) => {
                    return result.map(|stats| (stats, energy));
                }
                _ => break,
            }
        }
        Err(ErrorKind::ConnectionAborted.to_string())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{serve_connections, ServeConfig};
    use serde_json::{json, Value};
    use std::io::{BufRead, BufReader, Read, Write};
    use std::net::TcpListener;
    use std::time::Instant;

    const OPENAI: &str = "/v1/chat/completions";

    #[test]
    fn scheduler_publishes_vmm_stats_at_worker_start_and_after_batch() {
        use crate::metrics::VmmMetricsSnapshot;

        struct VmmMock {
            snap: VmmMetricsSnapshot,
            after_batch: VmmMetricsSnapshot,
        }
        impl BatchInferenceBackend for VmmMock {
            fn model_id(&self) -> &str {
                "vmm-mock"
            }
            fn max_batch_size(&self) -> usize {
                1
            }
            fn vmm_stats(&self) -> Option<VmmMetricsSnapshot> {
                Some(self.snap)
            }
            fn run_batch(&mut self, jobs: Vec<BatchRequest>) {
                self.snap = self.after_batch;
                for job in jobs {
                    job.finish(0, Ok(GenerateStats::default()));
                }
            }
        }

        let start = VmmMetricsSnapshot {
            reserved_virtual_bytes: 1_000,
            committed_physical_bytes: 200,
            peak_committed_bytes: 200,
            denied_total: 1,
        };
        let after = VmmMetricsSnapshot {
            reserved_virtual_bytes: 1_000,
            committed_physical_bytes: 400,
            peak_committed_bytes: 400,
            denied_total: 2,
        };

        let (tx, rx) = mpsc::channel();
        drop(tx);
        let metrics = ServerMetrics::new();
        run(VmmMock { snap: start, after_batch: start }, rx, &metrics);
        assert_eq!(metrics.vmm_stats(), start);
        let rendered = metrics.render();
        assert!(rendered.contains("bare_vmm_reserved_virtual_bytes 1000\n"), "{rendered}");
        assert!(rendered.contains("bare_vmm_committed_physical_bytes 200\n"), "{rendered}");
        assert!(rendered.contains("bare_vmm_peak_committed_bytes 200\n"), "{rendered}");
        assert!(rendered.contains("bare_vmm_denied_total 1\n"), "{rendered}");

        let (queue, rx) = RequestQueue::new(1);
        let metrics = Arc::new(ServerMetrics::new());
        let (job, events) = BatchRequest::channel(GenerateParams::default(), 1, false, metrics.clone());
        assert!(queue.try_reserve().unwrap().enqueue(job));
        drop(queue);
        run(VmmMock { snap: start, after_batch: after }, rx, &metrics);
        drop(events);
        assert_eq!(metrics.vmm_stats(), after);
        let rendered = metrics.render();
        assert!(rendered.contains("bare_vmm_reserved_virtual_bytes 1000\n"), "{rendered}");
        assert!(rendered.contains("bare_vmm_committed_physical_bytes 400\n"), "{rendered}");
        assert!(rendered.contains("bare_vmm_peak_committed_bytes 400\n"), "{rendered}");
        assert!(rendered.contains("bare_vmm_denied_total 2\n"), "{rendered}");
    }

    #[test]
    fn a_disconnect_releases_the_slot_of_a_queued_job() {
        let (queue, rx) = RequestQueue::new(1);
        let metrics = Arc::new(ServerMetrics::new());
        let request = || BatchRequest::channel(GenerateParams::default(), 1, false, metrics.clone());
        let (job, events) = request();
        let alive = Arc::downgrade(&job.alive);
        assert!(queue.try_reserve().unwrap().enqueue(job));
        assert!(queue.try_reserve().is_none());
        // Nobody reads the queue, as if the worker were busy.
        drop(events);
        assert_eq!(alive.strong_count(), 0, "the request itself must go, too");
        assert_eq!(queue.available.load(Ordering::Relaxed), 1);
        let snapshot = metrics.monitor.snapshot("test");
        assert_eq!(snapshot.recent_requests[0].status, crate::monitor::RequestStatus::Cancelled);

        // The worker skips it, and a dequeued job releases its slot only once.
        let (job, events) = request();
        assert!(queue.try_reserve().unwrap().enqueue(job));
        let Ok(Work::Generate(gone)) = rx.try_recv() else { unreachable!() };
        assert!(gone.take().is_none());
        let Ok(Work::Generate(queued)) = rx.try_recv() else { unreachable!() };
        let job = queued.take().unwrap();
        assert_eq!(queue.available.load(Ordering::Relaxed), 1);
        drop(events);
        assert!(job.is_cancelled());
        assert_eq!(queue.available.load(Ordering::Relaxed), 1);
    }

    #[test]
    fn requests_finish_with_their_last_choice() {
        let metrics = Arc::new(ServerMetrics::new());
        let request = |choices| {
            BatchRequest::channel(GenerateParams::default(), choices, false, metrics.clone())
        };
        let (job, events) = request(3);
        for index in [2, 0] {
            job.finish(index, Ok(GenerateStats::default()));
            assert!(events.stamps.finished.get().is_none());
        }
        let last = Instant::now();
        job.finish(1, Ok(GenerateStats::default()));
        assert!(*events.stamps.finished.get().unwrap() >= last);
        let (job, events) = request(2);
        job.finish(0, Err("failed".into()));
        assert!(events.stamps.finished.get().is_some());
    }

    #[test]
    fn checkpoint_timeout_and_worker_disconnect_are_busy() {
        let (queue, rx) = RequestQueue::new(1);
        assert!(matches!(
            queue.checkpoint_timeout(CheckpointOp::List, Duration::ZERO),
            Err(CheckpointError::Busy(_))
        ));
        let Work::Checkpoint(expired) = rx.recv().unwrap() else { unreachable!() };
        assert!(expired.deadline <= Instant::now());

        let caller = {
            let queue = queue.clone();
            std::thread::spawn(move || queue.checkpoint(CheckpointOp::List))
        };
        // Drop the worker after receiving the request but before replying.
        let work = rx.recv_timeout(Duration::from_secs(3)).unwrap();
        drop(rx);
        drop(work);
        assert!(matches!(caller.join().unwrap(), Err(CheckpointError::Busy(_))));
        assert!(matches!(queue.checkpoint(CheckpointOp::List), Err(CheckpointError::Busy(_))));
    }

    #[test]
    fn controls_and_batches_keep_fifo_order_and_skip_expired_mutations() {
        struct Recorder(mpsc::Sender<&'static str>);
        impl BatchInferenceBackend for Recorder {
            fn model_id(&self) -> &str { "recorder" }
            fn max_batch_size(&self) -> usize { 4 }
            fn run_batch(&mut self, jobs: Vec<BatchRequest>) {
                assert_eq!(jobs.len(), 1);
                self.0.send("generate").unwrap();
                jobs[0].finish(0, Ok(GenerateStats::default()));
            }
            fn unpin_checkpoint(&mut self, _: &CheckpointSelectorDto) -> Result<(), CheckpointError> {
                self.0.send("unpin").unwrap();
                Ok(())
            }
        }

        let (queue, rx) = RequestQueue::new(2);
        let metrics = Arc::new(ServerMetrics::new());
        let control = || CheckpointOp::Unpin(CheckpointSelectorDto::Id(1));
        assert!(matches!(
            queue.checkpoint_timeout(control(), Duration::ZERO),
            Err(CheckpointError::Busy(_))
        ));
        let mut clients = Vec::new();
        let mut replies = Vec::new();
        for _ in 0..2 {
            let (job, events) = BatchRequest::channel(GenerateParams::default(), 1, false, metrics.clone());
            assert!(queue.try_reserve().unwrap().enqueue(job));
            clients.push(events);
            let (reply, result) = mpsc::channel();
            queue.sender.send(Work::Checkpoint(Control {
                op: control(), reply, deadline: Instant::now() + Duration::from_secs(5),
            })).unwrap();
            replies.push(result);
        }
        let (tx, log) = mpsc::channel();
        drop(queue);
        run(Recorder(tx), rx, &metrics);
        assert_eq!(log.iter().collect::<Vec<_>>(), ["generate", "unpin", "generate", "unpin"]);
        for reply in replies {
            assert!(matches!(reply.recv(), Ok(Ok(CheckpointReply::Unpin { unpinned: true }))));
        }
    }

    #[test]
    #[cfg(target_os = "linux")]
    fn scheduler_worker_starts_on_gb10_p_cores() {
        if std::env::var_os("BARE_TEST_GB10").is_none()
            || std::env::var("BARE_NO_PIN").as_deref() == Ok("1")
        {
            return;
        }

        struct CheckAffinity;
        impl BatchInferenceBackend for CheckAffinity {
            fn model_id(&self) -> &str {
                "affinity-test"
            }
            fn max_batch_size(&self) -> usize {
                1
            }
            fn worker_start(&mut self) {
                let status = std::fs::read_to_string("/proc/thread-self/status").unwrap();
                let allowed = status
                    .lines()
                    .find_map(|line| line.strip_prefix("Cpus_allowed_list:"))
                    .unwrap();
                assert_eq!(allowed.trim(), "5-9,15-19");
            }
            fn run_batch(&mut self, _: Vec<BatchRequest>) {
                unreachable!("no jobs are queued by this test");
            }
        }

        let (tx, rx) = mpsc::channel();
        drop(tx);
        std::thread::spawn(move || run(CheckAffinity, rx, &ServerMetrics::new()))
            .join()
            .unwrap();
    }

    fn start(
        backend: impl BatchInferenceBackend + Send + 'static,
        connections: usize,
    ) -> std::net::SocketAddr {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        std::thread::spawn(move || {
            serve_connections(
                listener.incoming().take(connections),
                backend,
                ServeConfig {
                    max_queue: 2,
                    ..Default::default()
                },
            )
            .unwrap();
        });
        addr
    }

    fn http(
        addr: std::net::SocketAddr,
        method: &str,
        path: &str,
        body: Value,
    ) -> BufReader<TcpStream> {
        let mut stream = TcpStream::connect(addr).unwrap();
        stream
            .set_read_timeout(Some(Duration::from_secs(5)))
            .unwrap();
        let body = if body.is_null() {
            String::new()
        } else {
            body.to_string()
        };
        write!(
            stream,
            "{method} {path} HTTP/1.1\r\nConnection: close\r\nContent-Length: {}\r\n\r\n{body}",
            body.len()
        )
        .unwrap();
        BufReader::new(stream)
    }

    fn headers(response: &mut impl BufRead) -> String {
        let mut head = String::new();
        loop {
            let start = head.len();
            assert!(response.read_line(&mut head).unwrap() > 0);
            if &head[start..] == "\r\n" {
                return head;
            }
        }
    }

    fn frame(response: &mut impl BufRead) -> String {
        let mut data = String::new();
        loop {
            let start = data.len();
            assert!(response.read_line(&mut data).unwrap() > 0);
            if &data[start..] == "\n" {
                return data;
            }
        }
    }

    fn chat(prompt: &str) -> Value {
        json!({"messages":[{"role":"user","content":prompt}],"stream":true})
    }

    struct GateBackend {
        entered: mpsc::Sender<()>,
        release: mpsc::Receiver<()>,
        disconnected: mpsc::Sender<()>,
    }

    impl BatchInferenceBackend for GateBackend {
        fn request_validator(&self) -> crate::RequestValidator {
            Arc::new(|params| {
                if params.prompt == "overflow" {
                    return Err("overflow reached validation".into());
                }
                Ok(())
            })
        }
        fn model_id(&self) -> &str {
            "batch"
        }
        fn max_batch_size(&self) -> usize {
            2
        }
        fn run_batch(&mut self, jobs: Vec<BatchRequest>) {
            if jobs[0].params.prompt == "hold" {
                self.entered.send(()).unwrap();
                self.release.recv_timeout(Duration::from_secs(5)).unwrap();
                jobs[0].finish(0, Ok(GenerateStats::default()));
                return;
            }
            assert_eq!(jobs.len(), 2);
            for job in &jobs {
                job.event(0, StreamEvent::PrefillTokens(10));
                job.event(0, StreamEvent::OutputTokens(3));
                job.event(
                    0,
                    StreamEvent::Content(format!("first {}", job.params.prompt)),
                );
            }
            let cancelled = jobs
                .iter()
                .find(|job| job.params.prompt == "cancel")
                .unwrap();
            let other = jobs.iter().find(|job| job.params.prompt == "keep").unwrap();
            self.release.recv_timeout(Duration::from_secs(5)).unwrap();
            let deadline = Instant::now() + Duration::from_secs(3);
            while cancelled.event(0, StreamEvent::Content("probe".into())) {
                assert!(Instant::now() < deadline);
                std::thread::sleep(Duration::from_millis(10));
            }
            // A CPU stand-in for a committed model prefix. Cancelling one lane
            // does not prevent its state from being committed or the other lane
            // from invoking its own completion callback.
            cancelled.finish(
                0,
                Ok(GenerateStats {
                    prompt_tokens: 7,
                    cached_tokens: 4,
                    ..Default::default()
                }),
            );
            self.disconnected.send(()).unwrap();
            other.event(0, StreamEvent::Content("second keep".into()));
            other.finish(0, Ok(GenerateStats::default()));
        }
    }

    #[test]
    fn queues_concurrent_sse_and_cancels_one_lane() {
        let (entered, started) = mpsc::channel();
        let (unblock, release) = mpsc::channel();
        let (disconnected, cancelled) = mpsc::channel();
        let addr = start(
            GateBackend {
                entered,
                release,
                disconnected,
            },
            10,
        );
        let mut hold = http(addr, "POST", OPENAI, chat("hold"));
        assert!(headers(&mut hold).starts_with("HTTP/1.1 200"));
        started.recv_timeout(Duration::from_secs(3)).unwrap();

        let mut cancel = http(addr, "POST", OPENAI, chat("cancel"));
        assert!(headers(&mut cancel).starts_with("HTTP/1.1 200"));
        let mut keep = http(addr, "POST", OPENAI, chat("keep"));
        assert!(headers(&mut keep).starts_with("HTTP/1.1 200"));

        let mut rejected = http(addr, "POST", OPENAI, chat("overflow"));
        assert!(headers(&mut rejected).starts_with("HTTP/1.1 429"));
        assert_eq!(
            serde_json::from_reader::<_, Value>(rejected).unwrap()["error"]["type"],
            "rate_limit_error"
        );
        let mut rejected = http(
            addr,
            "POST",
            "/v1/messages",
            json!({
                "model":"batch","max_tokens":5,"messages":[{"role":"user","content":"overflow"}]
            }),
        );
        assert!(headers(&mut rejected).starts_with("HTTP/1.1 429"));
        let error: Value = serde_json::from_reader(rejected).unwrap();
        assert_eq!(error["type"], "error");
        assert_eq!(error["error"]["type"], "rate_limit_error");

        let snapshot = || {
            let mut response = http(addr, "GET", crate::monitor::MONITOR_PATH, Value::Null);
            assert!(headers(&mut response).starts_with("HTTP/1.1 200"));
            serde_json::from_reader::<_, crate::monitor::MonitorSnapshot>(response).unwrap()
        };
        let waiting = snapshot();
        assert_eq!(waiting.active_requests, 1);
        assert_eq!(waiting.queued_requests, 2);
        assert_eq!(waiting.output_tokens_total, 0);

        unblock.send(()).unwrap();
        assert!(frame(&mut cancel).contains("first cancel"));
        assert!(frame(&mut keep).contains("first keep"));
        let live = snapshot();
        assert_eq!(live.active_requests, 2);
        assert_eq!(live.queued_requests, 0);
        assert_eq!(live.output_tokens_total, 6);
        assert_eq!(live.prefill_tokens_total, Some(20));
        assert_eq!(live.recent_requests.len(), 3); // hold plus the two rejected requests
        let mut metrics = http(addr, "GET", "/metrics", Value::Null);
        assert!(headers(&mut metrics).starts_with("HTTP/1.1 200"));
        let mut report = String::new();
        metrics.read_to_string(&mut report).unwrap();
        assert!(report.contains("bare_active_requests 2\n"));

        drop(cancel);
        unblock.send(()).unwrap();
        cancelled.recv_timeout(Duration::from_secs(3)).unwrap();
        let mut rest = String::new();
        keep.read_to_string(&mut rest).unwrap();
        assert!(rest.contains("second keep") && rest.ends_with("data: [DONE]\n\n"));
        let mut metrics = http(addr, "GET", "/metrics", Value::Null);
        headers(&mut metrics);
        report.clear();
        metrics.read_to_string(&mut report).unwrap();
        assert!(report.contains("bare_prefix_cached_tokens_total 4\n"));
        let finished = snapshot();
        assert_eq!(finished.active_requests, 0);
        assert_eq!(finished.output_tokens_total, 6);
        assert_eq!(finished.recent_requests[1].status, crate::monitor::RequestStatus::Cancelled);
    }

    struct Choices;

    #[test]
    fn validating_requests_reserve_queue_space_and_return_it_on_error() {
        struct Validating {
            entered: mpsc::Sender<()>,
            release: Arc<std::sync::Mutex<mpsc::Receiver<()>>>,
        }
        impl InferenceBackend for Validating {
            fn model_id(&self) -> &str { "fixture" }
            fn request_validator(&self) -> crate::RequestValidator {
                let entered = self.entered.clone();
                let release = self.release.clone();
                Arc::new(move |params| {
                    if params.prompt == "validate" {
                        entered.send(()).unwrap();
                        release.lock().unwrap().recv_timeout(Duration::from_secs(5)).unwrap();
                        return Err("validation failed".into());
                    }
                    Ok(())
                })
            }
            fn generate_stream(&mut self, _: &GenerateParams, _: &mut dyn FnMut(StreamEvent) -> bool) -> Result<GenerateStats, String> {
                Ok(GenerateStats::default())
            }
        }
        let (entered, started) = mpsc::channel();
        let (unblock, release) = mpsc::channel();
        let addr = start(Validating { entered, release: Arc::new(std::sync::Mutex::new(release)) }, 4);
        let mut first = http(addr, "POST", OPENAI, chat("validate"));
        let mut second = http(addr, "POST", OPENAI, chat("validate"));
        for _ in 0..2 {
            started.recv_timeout(Duration::from_secs(3)).unwrap();
        }
        let mut overflow = http(addr, "POST", "/v1/completions", json!({"prompt":"overflow"}));
        assert!(headers(&mut overflow).starts_with("HTTP/1.1 429"));
        for _ in 0..2 { unblock.send(()).unwrap(); }
        assert!(headers(&mut first).starts_with("HTTP/1.1 400"));
        assert!(headers(&mut second).starts_with("HTTP/1.1 400"));
        let mut next = http(addr, "POST", OPENAI, chat("next"));
        assert!(headers(&mut next).starts_with("HTTP/1.1 200"));
    }

    #[test]
    fn telemetry_times_output_deltas_without_counting_them_as_tokens() {
        let metrics = Arc::new(ServerMetrics::new());
        let (job, _response) =
            BatchRequest::channel(GenerateParams::default(), 1, false, metrics.clone());
        assert!(job.event(0, StreamEvent::Content("first delta".into())));
        assert_eq!(metrics.monitor.snapshot("fixture").output_tokens_total, 0);

        assert!(job.finish(0, Ok(GenerateStats {
            completion_tokens: 3,
            ..Default::default()
        })));
        let snapshot = metrics.monitor.snapshot("fixture");
        assert!(snapshot.recent_requests[0].ttft_ms.is_some());
        assert_eq!(snapshot.output_tokens_total, 3);
    }

    #[test]
    fn telemetry_reconciles_final_counts_per_choice() {
        let metrics = Arc::new(ServerMetrics::new());
        let (job, _response) =
            BatchRequest::channel(GenerateParams::default(), 3, false, metrics.clone());
        assert!(job.event(0, StreamEvent::OutputTokens(5)));
        assert!(job.event(2, StreamEvent::OutputTokens(2)));
        assert_eq!(metrics.monitor.snapshot("fixture").output_tokens_total, 7);

        assert!(job.finish(0, Ok(GenerateStats { completion_tokens: 5, ..Default::default() })));
        assert_eq!(metrics.monitor.snapshot("fixture").output_tokens_total, 7);
        assert!(job.finish(1, Ok(GenerateStats { completion_tokens: 4, ..Default::default() })));
        job.cancel_choice(2);

        let snapshot = metrics.monitor.snapshot("fixture");
        assert_eq!(snapshot.output_tokens_total, 11);
        assert_eq!(snapshot.recent_requests[0].output_tokens, Some(11));
    }

    #[test]
    fn telemetry_retires_unstarted_choices_when_a_disconnected_lane_releases() {
        let metrics = Arc::new(ServerMetrics::new());
        let (peer, _peer_response) =
            BatchRequest::channel(GenerateParams::default(), 1, false, metrics.clone());
        let (job, response) =
            BatchRequest::channel(GenerateParams::default(), 3, false, metrics.clone());
        peer.monitor.as_ref().unwrap().activate();
        job.monitor.as_ref().unwrap().activate();
        job.defer_choices();
        for index in 0..2 {
            assert!(job.dispatch_choice(index));
            assert!(job.event(index, StreamEvent::Start {
                prompt_tokens: 4,
                cached_tokens: 0,
            }));
        }

        drop(response);
        job.cancel_choice(0);
        assert_eq!(metrics.monitor.snapshot("fixture").active_requests, 2);

        job.cancel_choice(1);
        let snapshot = metrics.monitor.snapshot("fixture");
        assert_eq!(snapshot.active_requests, 1);
        assert_eq!(snapshot.recent_requests.len(), 1);
        assert_eq!(snapshot.recent_requests[0].status, crate::monitor::RequestStatus::Cancelled);
    }

    #[test]
    fn telemetry_disconnect_retires_pending_choices_after_a_lane_has_already_finished() {
        let metrics = Arc::new(ServerMetrics::new());
        for result in [Ok(GenerateStats::default()), Err("fixture error".into())] {
            let (job, response) =
                BatchRequest::channel(GenerateParams::default(), 2, false, metrics.clone());
            job.monitor.as_ref().unwrap().activate();
            job.defer_choices();
            assert!(job.dispatch_choice(0));
            assert!(job.finish(0, result));
            assert_eq!(metrics.monitor.snapshot("fixture").active_requests, 1);
            drop(response);
            assert!(!job.dispatch_choice(1));
            assert_eq!(metrics.monitor.snapshot("fixture").active_requests, 0);
        }
        let snapshot = metrics.monitor.snapshot("fixture");
        assert_eq!(snapshot.recent_requests[0].status, crate::monitor::RequestStatus::Error);
        assert_eq!(snapshot.recent_requests[1].status, crate::monitor::RequestStatus::Cancelled);
    }

    #[test]
    fn telemetry_disconnect_waits_for_workers_that_have_not_emitted_start() {
        let metrics = Arc::new(ServerMetrics::new());
        let (job, response) =
            BatchRequest::channel(GenerateParams::default(), 2, false, metrics.clone());
        job.monitor.as_ref().unwrap().activate();
        drop(response);

        assert!(!job.finish(0, Ok(GenerateStats::default())));
        assert_eq!(metrics.monitor.snapshot("fixture").active_requests, 1);
        assert!(!job.finish(1, Err("fixture setup error".into())));

        let snapshot = metrics.monitor.snapshot("fixture");
        assert_eq!(snapshot.active_requests, 0);
        assert_eq!(snapshot.recent_requests.len(), 1);
        assert_eq!(snapshot.recent_requests[0].status, crate::monitor::RequestStatus::Error);
    }

    #[test]
    fn telemetry_omits_decode_rate_for_one_token() {
        let metrics = Arc::new(ServerMetrics::new());
        for completion_tokens in [1, 2] {
            let (job, _response) =
                BatchRequest::channel(GenerateParams::default(), 1, false, metrics.clone());
            assert!(job.finish(0, Ok(GenerateStats {
                completion_tokens,
                decode_tok_s: Some(125.0),
                ..Default::default()
            })));
        }

        let snapshot = metrics.monitor.snapshot("fixture");
        assert_eq!(snapshot.output_tokens_total, 3);
        assert_eq!(snapshot.recent_requests[0].decode_tok_s, Some(125.0));
        assert_eq!(snapshot.recent_requests[1].decode_tok_s, None);
    }

    #[test]
    fn telemetry_logs_accepted_per_round_only_for_single_speculative_requests() {
        let metrics = Arc::new(ServerMetrics::new());
        // Newest first in the snapshot, so finish in reverse.
        let cases = [
            (1, Some(2.394), Some(2.394)),
            (1, Some(0.0), Some(0.0)),
            (1, None, None),
            (1, Some(f64::NAN), None),
            (1, Some(-1.0), None),
            (2, Some(2.394), None),
        ];
        for (choices, accepted_per_round, _) in cases.into_iter().rev() {
            let (job, _response) =
                BatchRequest::channel(GenerateParams::default(), choices, false, metrics.clone());
            for choice in 0..choices {
                assert!(job.finish(choice, Ok(GenerateStats { accepted_per_round, ..Default::default() })));
            }
        }
        let snapshot = serde_json::json!(metrics.monitor.snapshot("fixture"));
        for (i, (.., logged)) in cases.into_iter().enumerate() {
            let row = snapshot["recent_requests"][i].as_object().unwrap();
            assert_eq!(row.get("accepted_per_round").map(|v| v.as_f64().unwrap()), logged, "{i}");
        }
    }

    #[test]
    fn telemetry_can_finish_before_sending_the_response() {
        let metrics = Arc::new(ServerMetrics::new());
        let (job, response) =
            BatchRequest::channel(GenerateParams::default(), 1, false, metrics.clone());
        job.monitor.as_ref().unwrap().activate();
        let result = Ok(GenerateStats { completion_tokens: 4, ..Default::default() });

        job.finish_telemetry(0, &result);
        let snapshot = metrics.monitor.snapshot("fixture");
        assert_eq!(snapshot.active_requests, 0);
        assert_eq!(snapshot.recent_requests[0].output_tokens, Some(4));
        assert!(matches!(response.receiver.try_recv(), Err(mpsc::TryRecvError::Empty)));

        assert!(job.finish(0, result));
        assert!(matches!(response.receiver.try_recv(), Ok(ServerChunk::Finished(0, Ok(_), _))));
        let snapshot = metrics.monitor.snapshot("fixture");
        assert_eq!(snapshot.output_tokens_total, 4);
        assert_eq!(snapshot.recent_requests.len(), 1);
    }

    #[test]
    fn telemetry_preserves_inference_error_when_response_teardown_cancels_other_choices() {
        let metrics = Arc::new(ServerMetrics::new());
        let (job, response) = BatchRequest::channel(GenerateParams::default(), 2, false, metrics.clone());
        assert!(job.finish(0, Err("fixture inference error".into())));
        drop(response);
        assert!(job.is_cancelled());
        drop(job);

        let snapshot = metrics.monitor.snapshot("fixture");
        assert_eq!(snapshot.queued_requests, 0);
        assert_eq!(snapshot.recent_requests.len(), 1);
        assert_eq!(snapshot.recent_requests[0].status, crate::monitor::RequestStatus::Error);
    }

    #[test]
    fn choice_params_borrows_the_first_choice_and_clones_only_later_choices() {
        use std::borrow::Cow;

        let params = GenerateParams {
            seed: Some(u64::MAX),
            messages: vec![serde_json::json!({"role":"user","content":"history"})],
            ..Default::default()
        };
        let (job, _response) =
            BatchRequest::channel(params, 3, false, Arc::new(ServerMetrics::new()));

        let first = job.choice_params_cow(0);
        assert_eq!(first.choice_count, 3);
        assert!(matches!(first, Cow::Borrowed(_)));

        let second = job.choice_params_cow(1);
        assert_eq!(second.choice_index, 1);
        assert_eq!(second.choice_count, 3);
        assert_eq!(second.seed, Some(0));
        assert!(matches!(second, Cow::Owned(_)));
    }

    impl InferenceBackend for Choices {
        fn model_id(&self) -> &str {
            "single"
        }
        fn generate_stream(
            &mut self,
            params: &GenerateParams,
            event: &mut dyn FnMut(StreamEvent) -> bool,
        ) -> Result<GenerateStats, String> {
            assert_eq!(params.choice_count, 3);
            event(StreamEvent::Content(params.seed.unwrap().to_string()));
            Ok(GenerateStats {
                prompt_tokens: 10,
                cached_tokens: if params.choice_index > 0 { 9 } else { 0 },
                completion_tokens: 2,
                ..Default::default()
            })
        }
    }

    #[test]
    fn returns_three_ordered_choices_and_validates_n_on_both_routes() {
        let addr = start(Choices, 6);
        for (path, mut body) in [
            (OPENAI, chat("seed")),
            ("/v1/completions", json!({"prompt":"seed"})),
        ] {
            body["stream"] = json!(false);
            body["seed"] = json!(u64::MAX);
            body["temperature"] = json!(0.7);
            body["n"] = json!(3);
            let mut response = http(addr, "POST", path, body.clone());
            assert!(headers(&mut response).starts_with("HTTP/1.1 200"));
            let full: Value = serde_json::from_reader(response).unwrap();
            for (i, seed) in [u64::MAX, 0, 1].into_iter().enumerate() {
                let choice = &full["choices"][i];
                assert_eq!(choice["index"], i);
                let text = if path == OPENAI {
                    &choice["message"]["content"]
                } else {
                    &choice["text"]
                };
                assert_eq!(text, &json!(seed.to_string()));
            }
            assert_eq!(
                full["usage"],
                json!({"prompt_tokens":30,"completion_tokens":6,
                "total_tokens":36,"prompt_tokens_details":{"cached_tokens":18}})
            );
            body["temperature"] = json!(0.0);
            let mut response = http(addr, "POST", path, body.clone());
            assert!(headers(&mut response).starts_with("HTTP/1.1 400"));
            body["n"] = json!(9);
            let mut response = http(addr, "POST", path, body);
            assert!(headers(&mut response).starts_with("HTTP/1.1 400"));
        }
    }
    struct OrderedBackend {
        seen: mpsc::Sender<(String, WireChat)>,
        cached: bool,
    }

    impl InferenceBackend for OrderedBackend {
        fn model_id(&self) -> &str {
            "qwen4-fixture"
        }
        fn multimodal_rejection(&self) -> Option<&'static str> {
            Some("Qwen4 vision/video inputs are not supported in BARE text-only mode")
        }
        fn uses_ordered_chat(&self) -> bool {
            true
        }
        fn validate_response_format(_: &ResponseFormat) -> Result<(), String> {
            Ok(())
        }
        fn count_wire_tokens(
            &mut self,
            params: &GenerateParams,
            wire: Option<&WireChat>,
        ) -> Result<usize, String> {
            self.seen
                .send((
                    params.qwen4_reasoning_effort().into(),
                    wire.unwrap().clone(),
                ))
                .unwrap();
            Ok(13)
        }
        fn generate_stream(
            &mut self,
            _: &GenerateParams,
            _: &mut dyn FnMut(StreamEvent) -> bool,
        ) -> Result<GenerateStats, String> {
            Err("ordered path is required by fixture".into())
        }
        fn generate_wire_stream(
            &mut self,
            params: &GenerateParams,
            wire: Option<&WireChat>,
            emit: &mut dyn FnMut(StreamEvent) -> bool,
        ) -> Result<GenerateStats, String> {
            let effort = params.qwen4_reasoning_effort();
            self.seen
                .send((effort.into(), wire.unwrap().clone()))
                .unwrap();
            let is_followup = params
                .messages
                .iter()
                .any(|message| message["role"] == "tool");
            let cached = if is_followup && self.cached { 7 } else { 0 };
            self.cached = params.tools.is_some();
            emit(StreamEvent::Start {
                prompt_tokens: 13,
                cached_tokens: cached,
            });
            if effort != "off" {
                emit(StreamEvent::Reasoning("checking".into()));
            }
            if params.response_format.is_structured() {
                emit(StreamEvent::Content("{\"answer\":true}".into()));
            } else {
                emit(StreamEvent::Content("done".into()));
                if params.tools.is_some() && !is_followup {
                    for (index, name, arguments) in [
                        (0, "lookup", r#"{"z":2,"a":true}"#),
                        (1, "write", r#"{"value":"42"}"#),
                    ] {
                        emit(StreamEvent::ToolCall {
                            index,
                            id: format!("call_{index}"),
                            name: name.into(),
                            arguments: arguments.into(),
                        });
                    }
                }
            }
            Ok(GenerateStats {
                prompt_tokens: 13,
                cached_tokens: cached,
                completion_tokens: 5,
                finish_reason: "stop".into(),
                ttft_ms: Some(1.5),
                decode_tok_s: Some(124.),
                accept_rate_pct: Some(75.),
                mean_k: Some(4.),
                accepted_per_round: Some(3.),
                ..Default::default()
            })
        }
    }

    fn raw_post(addr: std::net::SocketAddr, path: &str, body: &str) -> String {
        let mut stream = TcpStream::connect(addr).unwrap();
        stream
            .set_read_timeout(Some(Duration::from_secs(5)))
            .unwrap();
        write!(
            stream,
            "POST {path} HTTP/1.1\r\nConnection: close\r\nContent-Length: {}\r\n\r\n{body}",
            body.len()
        )
        .unwrap();
        let mut response = String::new();
        stream.read_to_string(&mut response).unwrap();
        response
    }

    #[test]
    fn qwen4_http_ordered_chat_effort_and_structured_responses() {
        let (seen, captured) = mpsc::channel();
        let addr = start(
            OrderedBackend {
                seen,
                cached: false,
            },
            12,
        );
        for effort in ["off", "low", "high", "xhigh"] {
            for stream in [false, true] {
                let body = format!(
                    r#"{{"messages":[{{"role":"user","content":"say"}}],"stream":{stream},
                    "reasoning_effort":"{effort}","tools":[{{"type":"function","function":{{"name":"lookup",
                    "parameters":{{"properties":{{"z":{{"type":"integer"}},"a":{{"type":"boolean"}}}}}}}}}}]}}"#
                );
                let response = raw_post(addr, OPENAI, &body);
                assert!(response.starts_with("HTTP/1.1 200"), "{response}");
                assert_eq!(response.contains("reasoning_content"), effort != "off");
                assert!(response.contains(r#""finish_reason":"tool_calls""#));
                assert!(response.contains("call_0") && response.contains("call_1"));
                assert!(!response.contains("<tool_call>"));
                if stream {
                    assert!(response.contains(r#""accept_rate_pct":75.0"#));
                    assert!(response.contains(r#""mean_k":4.0"#));
                    assert!(response.contains(r#""accepted_per_round":3.0"#));
                }
                let (received, wire) = captured.recv_timeout(Duration::from_secs(1)).unwrap();
                assert_eq!(received, effort);
                assert!(wire
                    .tools_json
                    .unwrap()
                    .contains(r#""z":{"type":"integer"},"a":{"type":"boolean"}"#));
            }
        }
        for stream in [false, true] {
            let body = format!(
                r#"{{"messages":[{{"role":"user","content":"answer"}}],"stream":{stream},
                "reasoning_effort":"high","response_format":{{"type":"json_schema",
                "json_schema":{{"name":"result","schema":{{"type":"object"}}}}}}}}"#
            );
            let response = raw_post(addr, OPENAI, &body);
            assert!(response.starts_with("HTTP/1.1 200"), "{response}");
            assert!(response.contains("reasoning_content"));
            assert!(response.contains(r#"{\"answer\":true}"#));
            captured.recv_timeout(Duration::from_secs(1)).unwrap();
        }
        for (body, expected) in [
            (
                r#"{"messages":[{"role":"user","content":"x"}],"reasoning_effort":"off","enable_thinking":true}"#,
                "conflict",
            ),
            (
                r#"{"messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":"https://example.invalid/photo"}}]}]}"#,
                "text-only mode",
            ),
        ] {
            let response = raw_post(addr, OPENAI, body);
            assert!(
                response.starts_with("HTTP/1.1 400")
                    && response.contains("invalid_request_error")
                    && response.contains(expected),
                "{response}"
            );
        }
    }

    #[test]
    fn qwen4_http_anthropic_cli_turn_and_ordered_tool_input() {
        let (seen, captured) = mpsc::channel();
        let addr = start(
            OrderedBackend {
                seen,
                cached: false,
            },
            5,
        );
        let first = r#"{"model":"qwen4","max_tokens":32,"stream":true,"system":[{"type":"text","text":"Use tools"}],
            "thinking":{"type":"enabled","budget_tokens":9000},"tools":[{"name":"lookup","input_schema":{"properties":{"z":{"type":"integer"},"a":{"type":"boolean"}}}}],
            "messages":[{"role":"user","content":"lookup"}]}"#;
        let response = raw_post(addr, "/v1/messages", first);
        assert!(response.starts_with("HTTP/1.1 200"));
        let thinking = response.find("thinking_delta").unwrap();
        let text = response.find("text_delta").unwrap();
        let tool = response.find(r#""type":"tool_use""#).unwrap();
        assert!(thinking < text && text < tool);
        assert!(response.contains(r#""stop_reason":"tool_use""#));
        assert!(response.contains(r#""decode_tok_s":124.0"#));
        let (effort, wire) = captured.recv_timeout(Duration::from_secs(1)).unwrap();
        assert_eq!(effort, "xhigh");
        assert!(wire
            .tools_json
            .unwrap()
            .contains(r#""z":{"type":"integer"},"a":{"type":"boolean"}"#));
        let followup = r#"{"model":"qwen4","max_tokens":32,"stream":true,"system":[{"type":"text","text":"Use tools"}],
            "thinking":{"type":"enabled","budget_tokens":9000},"tools":[{"name":"lookup","input_schema":{"properties":{"z":{"type":"integer"},"a":{"type":"boolean"}}}}],
            "messages":[{"role":"user","content":"lookup"},{"role":"assistant","content":[{"type":"tool_use","id":"call_0","name":"lookup","input":{"z":2,"a":{"y":true,"b":1}}}]},{"role":"user","content":[{"type":"tool_result","tool_use_id":"call_0","content":"found"}]}]}"#;
        let response = raw_post(addr, "/v1/messages", followup);
        assert!(response.contains(r#""cache_read_input_tokens":7"#));
        assert!(response.contains("thinking_delta"));
        let (effort, wire) = captured.recv_timeout(Duration::from_secs(1)).unwrap();
        assert_eq!(effort, "xhigh");
        assert!(wire
            .messages_json
            .contains(r#"{\"z\":2,\"a\":{\"y\":true,\"b\":1}}"#));
        let count = raw_post(addr, "/v1/messages/count_tokens", followup);
        assert!(count.contains(r#""input_tokens":13"#));
        captured.recv_timeout(Duration::from_secs(1)).unwrap();
        let disabled = raw_post(
            addr,
            "/v1/messages",
            r#"{"model":"qwen4","max_tokens":16,"thinking":{"type":"disabled"},"messages":[{"role":"user","content":"plain"}]}"#,
        );
        assert!(disabled.starts_with("HTTP/1.1 200") && !disabled.contains("thinking"));
        assert_eq!(
            captured.recv_timeout(Duration::from_secs(1)).unwrap().0,
            "off"
        );
        let rejected = raw_post(
            addr,
            "/v1/messages/count_tokens",
            r#"{"model":"qwen4","messages":[{"role":"user","content":[{"type":"tool_result","tool_use_id":"call_0","content":[{"type":"image","source":{"type":"base64","media_type":"image/png","data":"AA"}}]}]}]}"#,
        );
        assert!(rejected.starts_with("HTTP/1.1 400") && rejected.contains("text-only mode"));
    }

    /// Runs up to two jobs at once; each lasts until its prompt arrives on `finish`.
    struct JoiningBackend {
        started: mpsc::Sender<String>,
        finish: mpsc::Receiver<String>,
    }

    impl BatchInferenceBackend for JoiningBackend {
        fn model_id(&self) -> &str {
            "joining"
        }
        fn max_batch_size(&self) -> usize {
            2
        }
        fn run_batch(&mut self, _: Vec<BatchRequest>) {
            unreachable!()
        }
        fn run_batch_joinable(
            &mut self,
            mut jobs: Vec<BatchRequest>,
            next: &mut dyn FnMut(&Self, Duration) -> Option<BatchRequest>,
        ) {
            for job in &jobs {
                self.started.send(job.params.prompt.clone()).unwrap();
            }
            while !jobs.is_empty() {
                if let Ok(prompt) = self.finish.recv_timeout(Duration::from_millis(1)) {
                    let i = jobs.iter().position(|job| job.params.prompt == prompt).unwrap();
                    jobs.remove(i).finish(0, Ok(GenerateStats::default()));
                }
                if jobs.len() < 2 && !jobs.is_empty() {
                    if let Some(job) = next(self, Duration::from_millis(1)) {
                        self.started.send(job.params.prompt.clone()).unwrap();
                        jobs.push(job);
                    }
                }
            }
        }
    }

    #[test]
    fn a_job_joins_a_running_batch_and_leaves_the_metrics_when_done() {
        let (started, starts) = mpsc::channel();
        let (finish, finished) = mpsc::channel();
        let metrics = Arc::new(ServerMetrics::default());
        let (queue, rx) = RequestQueue::new(8);
        let send = |prompt: &str| {
            let params = GenerateParams { prompt: prompt.into(), ..Default::default() };
            let (job, events) = BatchRequest::channel(params, 1, false, metrics.clone());
            assert!(queue.try_reserve().unwrap().enqueue(job));
            events
        };
        let worker = {
            let metrics = metrics.clone();
            std::thread::spawn(move || run(JoiningBackend { started, finish: finished }, rx, &metrics))
        };
        let next = || starts.recv_timeout(Duration::from_secs(3)).unwrap();
        let active = |n: usize| {
            let deadline = Instant::now() + Duration::from_secs(3);
            while metrics.generations.stamp().active != n
                || !metrics.render().contains(&format!("bare_active_requests {n}\n"))
            {
                assert!(Instant::now() < deadline, "never {n} active");
                std::thread::sleep(Duration::from_millis(1));
            }
        };
        let a = send("a");
        assert_eq!(next(), "a");
        active(1);
        let b = send("b");
        assert_eq!(next(), "b");
        active(2);
        // Both lanes are taken, so `c` stays in the queue.
        let c = send("c");
        assert!(starts.recv_timeout(Duration::from_millis(30)).is_err());
        finish.send("a".into()).unwrap();
        assert_eq!(next(), "c");
        active(2);
        finish.send("c".into()).unwrap();
        active(1);
        finish.send("b".into()).unwrap();
        active(0);
        for events in [a, b, c] {
            let end = events.receiver.recv_timeout(Duration::from_secs(3)).unwrap();
            assert!(matches!(end, ServerChunk::Finished(0, Ok(_), _)));
        }
        drop(queue);
        worker.join().unwrap();
    }

    struct FourLaneBackend {
        holding: mpsc::Sender<()>,
        received: mpsc::Sender<usize>,
        proceed: mpsc::Receiver<()>,
    }

    impl BatchInferenceBackend for FourLaneBackend {
        fn model_id(&self) -> &str {
            "qwen4-four-lane"
        }
        fn max_batch_size(&self) -> usize {
            4
        }
        fn run_batch(&mut self, jobs: Vec<BatchRequest>) {
            if jobs[0].params.prompt == "hold" {
                self.holding.send(()).unwrap();
                self.proceed.recv_timeout(Duration::from_secs(3)).unwrap();
                jobs[0].finish(0, Ok(GenerateStats::default()));
                return;
            }
            self.received.send(jobs.len()).unwrap();
            for job in &jobs {
                job.event(0, StreamEvent::Content(job.params.prompt.clone()));
            }
            if let Some(cancel) = jobs.iter().find(|job| job.params.prompt == "cancel") {
                let deadline = Instant::now() + Duration::from_secs(3);
                while !cancel.is_cancelled() {
                    assert!(Instant::now() < deadline);
                    std::thread::sleep(Duration::from_millis(5));
                }
            }
            for job in jobs.iter().filter(|job| !job.is_cancelled()) {
                assert!(job.event(0, StreamEvent::Content(" tail".into())));
                assert!(job.finish(
                    0,
                    Ok(GenerateStats {
                        finish_reason: "stop".into(),
                        ..Default::default()
                    })
                ));
            }
        }
    }

    #[test]
    fn qwen4_http_four_lane_sse_disconnect_is_isolated() {
        let (holding, held) = mpsc::channel();
        let (received, batches) = mpsc::channel();
        let (proceed, release) = mpsc::channel();
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let server = std::thread::spawn(move || {
            serve_connections(
                listener.incoming().take(5),
                FourLaneBackend {
                    holding,
                    received,
                    proceed: release,
                },
                ServeConfig::default(),
            )
            .unwrap();
        });
        let mut hold = http(addr, "POST", OPENAI, chat("hold"));
        assert!(headers(&mut hold).starts_with("HTTP/1.1 200"));
        held.recv_timeout(Duration::from_secs(3)).unwrap();
        let mut clients: Vec<_> = ["a", "cancel", "b", "c"]
            .into_iter()
            .map(|prompt| {
                let mut client = http(addr, "POST", OPENAI, chat(prompt));
                assert!(headers(&mut client).starts_with("HTTP/1.1 200"));
                (prompt, client)
            })
            .collect();
        proceed.send(()).unwrap();
        assert_eq!(batches.recv_timeout(Duration::from_secs(3)).unwrap(), 4);
        let (_, mut cancelled) = clients.remove(1);
        assert!(frame(&mut cancelled).contains(r#""content":"cancel""#));
        cancelled
            .get_ref()
            .shutdown(std::net::Shutdown::Both)
            .unwrap();
        drop(cancelled);
        for (prompt, mut client) in clients {
            assert!(frame(&mut client).contains(&format!(r#""content":"{prompt}""#)));
            assert!(frame(&mut client).contains(r#""content":" tail""#));
            assert!(frame(&mut client).contains(r#""finish_reason":"stop""#));
            assert!(frame(&mut client).contains("[DONE]"));
        }
        server.join().unwrap();
    }
    type BatchLog = Arc<std::sync::Mutex<Vec<Vec<(String, String)>>>>;

    /// Records each batch as `(resolved model, prompt)` pairs; a `hold` prompt blocks the
    /// worker so later requests queue up behind it.
    struct AffinityBackend {
        entered: mpsc::Sender<()>,
        release: mpsc::Receiver<()>,
        batches: BatchLog,
    }

    impl BatchInferenceBackend for AffinityBackend {
        fn model_id(&self) -> &str {
            "base-model"
        }
        fn listed_models(&self) -> Vec<crate::ServedModelInfo> {
            ["base-model", "coder", "writer"]
                .iter()
                .map(|id| crate::ServedModelInfo { id: (*id).into(), root: None, parent: None })
                .collect()
        }
        fn max_batch_size(&self) -> usize {
            4
        }
        fn run_batch(&mut self, jobs: Vec<BatchRequest>) {
            let batch: Vec<(String, String)> = jobs
                .iter()
                .map(|j| (j.resolved_model.clone().unwrap(), j.params.prompt.clone()))
                .collect();
            self.batches.lock().unwrap().push(batch);
            if jobs[0].params.prompt == "hold" {
                self.entered.send(()).unwrap();
                self.release.recv_timeout(Duration::from_secs(5)).unwrap();
            }
            for job in &jobs {
                job.event(0, StreamEvent::Content(format!("done {}", job.params.prompt)));
                job.finish(0, Ok(GenerateStats::default()));
            }
        }
    }

    #[test]
    fn batches_only_group_jobs_resolved_to_the_same_model() {
        let (entered, started) = mpsc::channel();
        let (unblock, release) = mpsc::channel();
        let batches = Arc::new(std::sync::Mutex::new(Vec::new()));
        let backend = AffinityBackend { entered, release, batches: batches.clone() };
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        std::thread::spawn(move || {
            serve_connections(
                listener.incoming().take(7),
                backend,
                ServeConfig { max_queue: 8, ..Default::default() },
            )
            .unwrap();
        });
        let request = |prompt: &str, model: Option<&str>| {
            let mut body = chat(prompt);
            if let Some(m) = model {
                body["model"] = json!(m);
            }
            let mut r = http(addr, "POST", OPENAI, body);
            // SSE headers are written once the job is queued, so arrival order is fixed.
            assert!(headers(&mut r).starts_with("HTTP/1.1 200"));
            r
        };
        let hold = request("hold", None);
        started.recv_timeout(Duration::from_secs(3)).unwrap();
        let queued = [
            request("c1", Some("coder")),
            request("w1", Some("writer")),
            request("c2", Some("coder")),
            request("b1", None),
            request("w2", Some("writer")),
        ];
        // An unknown model fails up front and never occupies a lane.
        let mut ghost = http(addr, "POST", OPENAI, {
            let mut b = chat("g");
            b["model"] = json!("ghost");
            b
        });
        assert!(headers(&mut ghost).starts_with("HTTP/1.1 404"));
        unblock.send(()).unwrap();
        for mut r in std::iter::once(hold).chain(queued) {
            let mut rest = String::new();
            r.read_to_string(&mut rest).unwrap();
            assert!(rest.contains("done ") && rest.ends_with("data: [DONE]\n\n"), "{rest}");
        }
        let pair = |m: &str, p: &str| (m.to_owned(), p.to_owned());
        assert_eq!(
            *batches.lock().unwrap(),
            vec![
                vec![pair("base-model", "hold")],
                // Head of line (c1) keeps its turn and takes the later c2 with it.
                vec![pair("coder", "c1"), pair("coder", "c2")],
                // w1 arrived before b1, so it leads the next batch.
                vec![pair("writer", "w1"), pair("writer", "w2")],
                vec![pair("base-model", "b1")],
            ]
        );
    }
    /// Records each batch as `(resolved model, prompt)`; a `hold` prompt blocks the worker.
    /// Accepts mixed models in one batch.
    struct HeteroBackend {
        entered: mpsc::Sender<()>,
        release: mpsc::Receiver<()>,
        batches: BatchLog,
    }

    impl BatchInferenceBackend for HeteroBackend {
        fn model_id(&self) -> &str {
            "base-model"
        }
        fn listed_models(&self) -> Vec<crate::ServedModelInfo> {
            ["base-model", "coder", "writer"]
                .iter()
                .map(|id| crate::ServedModelInfo {
                    id: (*id).into(),
                    root: None,
                    parent: (*id != "base-model").then(|| "base-model".into()),
                })
                .collect()
        }
        fn supports_heterogeneous_models(&self) -> bool {
            true
        }
        fn max_batch_size(&self) -> usize {
            4
        }
        fn run_batch(&mut self, jobs: Vec<BatchRequest>) {
            let batch: Vec<(String, String)> = jobs
                .iter()
                .map(|j| (j.resolved_model.clone().unwrap(), j.params.prompt.clone()))
                .collect();
            self.batches.lock().unwrap().push(batch);
            if jobs[0].params.prompt == "hold" {
                self.entered.send(()).unwrap();
                self.release.recv_timeout(Duration::from_secs(5)).unwrap();
            }
            // Every lane reports the model it ran under, so a wrong echo is visible.
            for job in &jobs {
                job.event(0, StreamEvent::Start { prompt_tokens: 1, cached_tokens: 0 });
                job.event(0, StreamEvent::Content(format!("ran {}", job.resolved_model.as_deref().unwrap())));
                job.finish(0, Ok(GenerateStats { prompt_tokens: 1, completion_tokens: 1, ..Default::default() }));
            }
        }
    }

    #[test]
    fn heterogeneous_batch_runs_mixed_loras_together_and_echoes_each_model() {
        let (entered, started) = mpsc::channel();
        let (unblock, release) = mpsc::channel();
        let batches = Arc::new(std::sync::Mutex::new(Vec::new()));
        let backend = HeteroBackend { entered, release, batches: batches.clone() };
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        std::thread::spawn(move || {
            serve_connections(
                listener.incoming().take(6),
                backend,
                ServeConfig { max_queue: 8, ..Default::default() },
            )
            .unwrap();
        });
        let mut hold = http(addr, "POST", OPENAI, chat("hold"));
        assert!(headers(&mut hold).starts_with("HTTP/1.1 200"));
        started.recv_timeout(Duration::from_secs(3)).unwrap();

        // Four requests for three different models across three routes, streaming and not.
        let mut c1 = http(addr, "POST", OPENAI, json!({"model":"coder","stream":true,
            "messages":[{"role":"user","content":"c1"}]}));
        assert!(headers(&mut c1).starts_with("HTTP/1.1 200"));
        let w1 = http(addr, "POST", "/v1/completions", json!({"model":"writer","prompt":"w1"}));
        let mut b1 = http(addr, "POST", "/v1/messages", json!({"model":"base","max_tokens":4,"stream":true,
            "messages":[{"role":"user","content":"b1"}]}));
        assert!(headers(&mut b1).starts_with("HTTP/1.1 200"));
        let c2 = http(addr, "POST", "/v1/messages", json!({"model":"coder","max_tokens":4,
            "messages":[{"role":"user","content":"c2"}]}));
        // An unknown adapter is refused up front and never joins a batch.
        let mut ghost = http(addr, "POST", OPENAI, json!({"model":"ghost",
            "messages":[{"role":"user","content":"g"}]}));
        assert!(headers(&mut ghost).starts_with("HTTP/1.1 404"));
        // The two non-streaming requests have no header to wait for; let them queue.
        std::thread::sleep(Duration::from_millis(300));
        unblock.send(()).unwrap();

        let body = |mut r: BufReader<TcpStream>| {
            let mut all = String::new();
            r.read_to_string(&mut all).unwrap();
            all
        };
        let json_body = |r: BufReader<TcpStream>| -> Value {
            let all = body(r);
            assert!(all.starts_with("HTTP/1.1 200"), "{all}");
            serde_json::from_str(all.split_once("\r\n\r\n").unwrap().1).unwrap()
        };
        drop(body(hold));
        // OpenAI chat SSE: every chunk echoes "coder".
        let sse = body(c1);
        let chunks: Vec<Value> = sse
            .lines()
            .filter_map(|l| l.strip_prefix("data: "))
            .filter(|d| *d != "[DONE]")
            .map(|d| serde_json::from_str(d).unwrap())
            .collect();
        assert!(!chunks.is_empty() && chunks.iter().all(|c| c["model"] == "coder"), "{sse}");
        assert!(sse.contains("ran coder"));
        // OpenAI completions JSON: "writer".
        let v = json_body(w1);
        assert_eq!((v["model"].as_str(), v["choices"][0]["text"].as_str()), (Some("writer"), Some("ran writer")));
        // Anthropic SSE: message_start echoes the base model the "base" alias resolved to.
        let sse = body(b1);
        let start = sse.lines().find(|l| l.starts_with("data: ") && l.contains("message_start")).unwrap();
        let start: Value = serde_json::from_str(start.strip_prefix("data: ").unwrap()).unwrap();
        assert_eq!(start["message"]["model"], "base-model");
        assert!(sse.contains("ran base-model"));
        // Anthropic JSON: "coder".
        let v = json_body(c2);
        assert_eq!((v["model"].as_str(), v["content"][0]["text"].as_str()), (Some("coder"), Some("ran coder")));

        let batches = batches.lock().unwrap();
        assert_eq!(batches.len(), 2, "{batches:?}");
        assert_eq!(batches[0], vec![("base-model".to_owned(), "hold".to_owned())]);
        // One run_batch call with all four lanes and three different adapters.
        let mixed = &batches[1];
        assert_eq!(mixed.len(), 4, "{mixed:?}");
        let mut models: Vec<&str> = mixed.iter().map(|(m, _)| m.as_str()).collect();
        models.sort_unstable();
        assert_eq!(models, ["base-model", "coder", "coder", "writer"]);
        // FIFO: the first streamed request leads the batch.
        assert_eq!(mixed[0], ("coder".to_owned(), "c1".to_owned()));
        assert!(!mixed.iter().any(|(m, _)| m == "ghost"));
    }
    /// Resolves names to a versioned canonical ID that the connection-side catalog cannot
    /// know, so responses must take `job.resolved_model` from the worker.
    struct VersionedIds;

    impl BatchInferenceBackend for VersionedIds {
        fn model_id(&self) -> &str {
            "base-model"
        }
        fn resolve_requested_model(&self, requested: Option<&str>) -> Result<String, String> {
            Ok(format!("{}@v2", requested.unwrap_or("base-model")))
        }
        fn supports_heterogeneous_models(&self) -> bool {
            true
        }
        fn max_batch_size(&self) -> usize {
            4
        }
        fn run_batch(&mut self, jobs: Vec<BatchRequest>) {
            for job in &jobs {
                job.event(0, StreamEvent::Content("x".into()));
                job.finish(0, Ok(GenerateStats::default()));
            }
        }
    }

    #[test]
    fn responses_echo_the_worker_resolved_model() {
        let addr = start(VersionedIds, 4);
        let read = |mut r: BufReader<TcpStream>| {
            let mut all = String::new();
            r.read_to_string(&mut all).unwrap();
            all
        };
        let body = |all: &str| -> Value { serde_json::from_str(all.split_once("\r\n\r\n").unwrap().1).unwrap() };
        let all = read(http(addr, "POST", OPENAI, json!({"model":"m1","messages":[{"role":"user","content":"x"}]})));
        assert_eq!(body(&all)["model"], "m1@v2", "{all}");
        let all = read(http(addr, "POST", OPENAI, json!({"model":"m2","stream":true,"messages":[{"role":"user","content":"x"}]})));
        assert!(all.contains(r#""model":"m2@v2""#) && !all.contains(r#""model":"m2""#), "{all}");
        let all = read(http(addr, "POST", "/v1/completions", json!({"model":"m3","prompt":"x"})));
        assert_eq!(body(&all)["model"], "m3@v2", "{all}");
        let all = read(http(addr, "POST", "/v1/messages", json!({"model":"m4","max_tokens":4,"messages":[{"role":"user","content":"x"}]})));
        assert_eq!(body(&all)["model"], "m4@v2", "{all}");
    }

    struct DeferredSpill {
        entered: mpsc::Sender<()>,
        release: std::sync::Mutex<mpsc::Receiver<()>>,
        done: mpsc::Sender<()>,
    }

    impl InferenceBackend for DeferredSpill {
        fn model_id(&self) -> &str {
            "deferred"
        }
        fn generate_stream(
            &mut self,
            _params: &GenerateParams,
            on_event: &mut dyn FnMut(StreamEvent) -> bool,
        ) -> Result<GenerateStats, String> {
            assert!(on_event(StreamEvent::Content("hello!".into())));
            Ok(GenerateStats {
                prompt_tokens: 4,
                completion_tokens: 2,
                finish_reason: "stop".into(),
                ..Default::default()
            })
        }
        fn after_turn(&mut self) -> bool {
            let _ = self.entered.send(());
            let _ = self.release.lock().unwrap().recv_timeout(Duration::from_secs(3));
            let _ = self.done.send(());
            true
        }
    }

    #[test]
    fn after_turn_does_not_block_sse_done_and_records_spill() {
        let (entered_tx, entered_rx) = mpsc::channel();
        let (release_tx, release_rx) = mpsc::channel();
        let (done_tx, done_rx) = mpsc::channel();
        let addr = start(
            DeferredSpill {
                entered: entered_tx,
                release: std::sync::Mutex::new(release_rx),
                done: done_tx,
            },
            4,
        );
        let mut resp = http(
            addr,
            "POST",
            OPENAI,
            json!({"stream": true, "stream_options": {"include_usage": true}, "messages": [{"role": "user", "content": "hi"}]}),
        );
        entered_rx.recv_timeout(Duration::from_secs(3)).unwrap();
        // While `after_turn` is still blocked on `release_rx`, the client must already receive
        // the full SSE stream including usage and `data: [DONE]`.
        let mut sse = String::new();
        resp.read_to_string(&mut sse).unwrap();
        assert!(sse.contains("hello!") && sse.ends_with("data: [DONE]\n\n"), "{sse}");

        release_tx.send(()).unwrap();
        done_rx.recv_timeout(Duration::from_secs(3)).unwrap();
        let mut metrics = http(addr, "GET", "/metrics", Value::Null);
        headers(&mut metrics);
        let mut report = String::new();
        metrics.read_to_string(&mut report).unwrap();
        assert!(report.contains("bare_ssd_spills_total 1\n"), "{report}");
    }
}
