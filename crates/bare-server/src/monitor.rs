//! Bounded, stats-only telemetry for the serving dashboard.

use serde::{Deserialize, Serialize};
use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, Mutex};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use crate::{metrics::parse_meminfo_bytes, GenerateStats, SoloSpecStats};

pub const MONITOR_PATH: &str = "/telemetry/v1";
const RECENT_LIMIT: usize = 32;

#[derive(Debug, Deserialize, Serialize)]
pub struct MonitorSnapshot {
    pub instance_id: String,
    pub sample_ms: u64,
    pub model: String,
    #[serde(default)]
    pub solospec_loaded: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_seq_len: Option<usize>,
    pub output_tokens_total: u64,
    pub prefill_tokens_total: Option<u64>,
    pub active_requests: usize,
    pub queued_requests: usize,
    pub memory: Option<UnifiedMemory>,
    pub gpu_power_mw: Option<u32>,
    pub recent_requests: Vec<RecentRequest>,
}

#[derive(Debug, Deserialize, Serialize)]
pub struct UnifiedMemory {
    pub total_bytes: u64,
    pub available_bytes: u64,
}

impl UnifiedMemory {
    fn read() -> Option<Self> {
        let text = std::fs::read_to_string("/proc/meminfo").ok()?;
        let total_bytes = parse_meminfo_bytes(&text, "MemTotal:")?;
        let available_bytes = parse_meminfo_bytes(&text, "MemAvailable:")?;
        (total_bytes > 0 && available_bytes <= total_bytes).then_some(Self {
            total_bytes,
            available_bytes,
        })
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum RequestStatus {
    Done,
    Error,
    Cancelled,
    Rejected,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct RecentRequest {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub solospec: Option<SoloSpecStats>,
    pub finished_at_ms: u64,
    pub status: RequestStatus,
    pub prompt_tokens: Option<usize>,
    pub cached_tokens: Option<usize>,
    pub output_tokens: Option<usize>,
    pub decode_tok_s: Option<f64>,
    /// Mean accepted draft tokens per speculative round of a single-choice request.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub accepted_per_round: Option<f64>,
    /// Time from enqueue to the first observed output across all choices.
    pub ttft_ms: Option<f64>,
    pub duration_ms: u64,
}

#[derive(Default)]
struct Activity {
    solospec_loaded: bool,
    max_seq_len: Option<usize>,
    served: u64,
    queued: usize,
    active: usize,
    recent: VecDeque<RecentRequest>,
}

/// Read-only view for the local serving terminal. The lifetime request
/// count is independent of the bounded history and the number of choices.
pub struct LiveMonitor(pub(crate) Arc<Monitor>);

impl LiveMonitor {
    pub fn sample(&self, model: &str) -> (MonitorSnapshot, u64) {
        self.0.sample(model)
    }
}

pub(crate) struct Monitor {
    started: Instant,
    instance_id: String,
    output_tokens: AtomicU64,
    prefilled_tokens: Arc<AtomicU64>,
    activity: Mutex<Activity>,
    #[cfg(target_os = "linux")]
    power: crate::power::GpuPower,
}

impl Default for Monitor {
    fn default() -> Self {
        static NEXT_INSTANCE: AtomicU64 = AtomicU64::new(0);
        let wall_time = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default();
        Self {
            started: Instant::now(),
            instance_id: format!(
                "{}-{}-{}",
                std::process::id(),
                wall_time.as_nanos(),
                NEXT_INSTANCE.fetch_add(1, Relaxed),
            ),
            output_tokens: AtomicU64::new(0),
            prefilled_tokens: Arc::default(),
            activity: Mutex::default(),
            #[cfg(target_os = "linux")]
            power: crate::power::GpuPower::default(),
        }
    }
}

impl Monitor {
    pub(crate) fn prefill_counter(&self) -> Arc<AtomicU64> {
        self.prefilled_tokens.clone()
    }

    pub(crate) fn instance_id(&self) -> &str {
        &self.instance_id
    }

    /// Time since the server started, as `MonitorSnapshot::sample_ms`.
    pub(crate) fn now_ms(&self) -> u64 {
        self.started.elapsed().as_millis() as u64
    }

    /// The last background sample of the GPU's power.
    pub(crate) fn gpu_power_mw(&self) -> Option<u32> {
        #[cfg(target_os = "linux")]
        {
            self.power.milliwatts()
        }
        #[cfg(not(target_os = "linux"))]
        None
    }

    pub(crate) fn sample_gpu_energy(&self) -> Option<crate::power::EnergySample> {
        #[cfg(target_os = "linux")]
        {
            self.power.sample()
        }
        #[cfg(not(target_os = "linux"))]
        {
            let _ = self;
            None
        }
    }

    pub(crate) fn integrate_gpu_joules(&self, t0: Instant, t1: Instant) -> Option<f64> {
        #[cfg(target_os = "linux")]
        {
            self.power.trapezoid_joules(t0, t1)
        }
        #[cfg(not(target_os = "linux"))]
        {
            let _ = (self, t0, t1);
            None
        }
    }

    pub(crate) fn set_engine(&self, solospec_loaded: bool, max_seq_len: Option<usize>) {
        let mut activity = self.activity.lock().unwrap();
        activity.solospec_loaded = solospec_loaded;
        activity.max_seq_len = max_seq_len;
    }

    pub(crate) fn snapshot(&self, model: &str) -> MonitorSnapshot {
        self.sample(model).0
    }

    fn sample(&self, model: &str) -> (MonitorSnapshot, u64) {
        let memory = UnifiedMemory::read();
        let gpu_power_mw = self.gpu_power_mw();
        let activity = self.activity.lock().unwrap();
        let prefilled = self.prefilled_tokens.load(Relaxed);
        let snapshot = MonitorSnapshot {
            instance_id: self.instance_id.clone(),
            sample_ms: self.now_ms(),
            model: model.to_owned(),
            solospec_loaded: activity.solospec_loaded,
            max_seq_len: activity.max_seq_len,
            output_tokens_total: self.output_tokens.load(Relaxed),
            prefill_tokens_total: (prefilled > 0).then_some(prefilled),
            active_requests: activity.active,
            queued_requests: activity.queued,
            memory,
            gpu_power_mw,
            recent_requests: activity.recent.iter().rev().cloned().collect(),
        };
        (snapshot, activity.served)
    }

    pub(crate) fn request(
        self: &Arc<Self>,
        choices: usize,
        cancelled: Arc<AtomicBool>,
    ) -> MonitoredRequest {
        self.activity.lock().unwrap().queued += 1;
        MonitoredRequest {
            monitor: self.clone(),
            started: Instant::now(),
            cancelled,
            state: Mutex::new(RequestState {
                phase: Phase::Queued,
                choices: vec![
                    ChoiceState {
                        dispatched: true,
                        finished: false,
                        observed_output: 0,
                    };
                    choices
                ],
                failed: false,
                cancelled: false,
                prompt: None,
                cached: None,
                output: None,
                rate: None,
                accepted_per_round: None,
                solospec: None,
                first_output_ms: None,
            }),
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Phase {
    Queued,
    Active,
    Finished,
}

#[derive(Clone)]
struct ChoiceState {
    dispatched: bool,
    finished: bool,
    observed_output: usize,
}

struct RequestState {
    phase: Phase,
    choices: Vec<ChoiceState>,
    failed: bool,
    cancelled: bool,
    prompt: Option<usize>,
    cached: Option<usize>,
    output: Option<usize>,
    rate: Option<f64>,
    accepted_per_round: Option<f64>,
    solospec: Option<SoloSpecStats>,
    first_output_ms: Option<f64>,
}

pub(crate) struct MonitoredRequest {
    monitor: Arc<Monitor>,
    started: Instant,
    cancelled: Arc<AtomicBool>,
    state: Mutex<RequestState>,
}

impl MonitoredRequest {
    pub(crate) fn output(&self, index: usize, tokens: Option<usize>) {
        let mut state = self.state.lock().unwrap();
        if tokens == Some(0) || state.phase == Phase::Finished {
            return;
        }
        let Some(choice) = state.choices.get_mut(index).filter(|choice| !choice.finished) else {
            return;
        };
        choice.observed_output += tokens.unwrap_or(0);
        state
            .first_output_ms
            .get_or_insert_with(|| self.started.elapsed().as_secs_f64() * 1000.0);
        if let Some(tokens) = tokens {
            *state.output.get_or_insert(0) += tokens;
            self.monitor.output_tokens.fetch_add(tokens as u64, Relaxed);
        }
    }

    pub(crate) fn prefill(&self, tokens: usize) {
        self.monitor
            .prefilled_tokens
            .fetch_add(tokens as u64, Relaxed);
    }

    pub(crate) fn activate(&self) {
        let mut state = self.state.lock().unwrap();
        if state.phase == Phase::Queued {
            let mut activity = self.monitor.activity.lock().unwrap();
            activity.queued -= 1;
            activity.active += 1;
            state.phase = Phase::Active;
        }
    }

    pub(crate) fn prompt(&self, choice: usize, tokens: usize, cached: usize) {
        if choice == 0 {
            let mut state = self.state.lock().unwrap();
            state.prompt = Some(tokens);
            state.cached = Some(cached);
        }
    }

    pub(crate) fn defer_choices(&self) {
        let mut state = self.state.lock().unwrap();
        for choice in &mut state.choices {
            choice.dispatched = false;
        }
        if self.cancelled.load(Relaxed) {
            self.retire_undispatched(&mut state);
        }
    }

    pub(crate) fn dispatch_choice(&self, index: usize) -> bool {
        let mut state = self.state.lock().unwrap();
        if self.cancelled.load(Relaxed) {
            return false;
        }
        let Some(choice) = state.choices.get_mut(index).filter(|choice| !choice.finished) else {
            return false;
        };
        choice.dispatched = true;
        true
    }

    pub(crate) fn disconnect(&self) {
        let mut state = self.state.lock().unwrap();
        self.retire_undispatched(&mut state);
    }

    fn retire_undispatched(&self, state: &mut RequestState) {
        for choice in &mut state.choices {
            if !choice.dispatched {
                choice.finished = true;
            }
        }
        self.finish_if_complete(state);
    }

    pub(crate) fn finish(&self, choice: usize, result: &Result<GenerateStats, String>) {
        self.finish_choice(choice, Some(result));
    }

    pub(crate) fn cancel(&self, choice: usize) {
        self.finish_choice(choice, None);
    }

    fn finish_choice(&self, choice: usize, result: Option<&Result<GenerateStats, String>>) {
        let mut state = self.state.lock().unwrap();
        if state.phase == Phase::Finished {
            return;
        }
        let Some(choice_state) = state.choices.get_mut(choice).filter(|choice| !choice.finished) else {
            return;
        };
        choice_state.finished = true;
        let observed = choice_state.observed_output;
        match result {
            Some(Ok(stats)) => {
                // Later choices can internally reuse the first choice's prompt.
                if choice == 0 {
                    state.prompt = Some(stats.prompt_tokens);
                    state.cached = Some(stats.cached_tokens);
                }
                let unreported = stats.completion_tokens.saturating_sub(observed);
                if let Some(counts) = stats.solospec {
                    state.solospec = Some(state.solospec.map_or(counts, |prev| prev.combine(counts)));
                }
                *state.output.get_or_insert(0) += unreported;
                self.monitor.output_tokens.fetch_add(unreported as u64, Relaxed);
                if state.choices.len() == 1 {
                    state.rate = stats.decode_tok_s.filter(|v| {
                        stats.completion_tokens > 1 && v.is_finite() && *v > 0.0
                    });
                    state.accepted_per_round =
                        stats.accepted_per_round.filter(|v| v.is_finite() && *v >= 0.0);
                }
                if stats.finish_reason == "cancelled" {
                    state.cancelled = true;
                }
            }
            Some(Err(_)) => state.failed = true,
            None => state.cancelled = true,
        }
        self.finish_if_complete(&mut state);
    }

    fn finish_if_complete(&self, state: &mut RequestState) {
        if state.phase != Phase::Finished && state.choices.iter().all(|choice| choice.finished) {
            let status = if state.failed {
                RequestStatus::Error
            } else if state.cancelled || self.cancelled.load(Relaxed) {
                RequestStatus::Cancelled
            } else {
                RequestStatus::Done
            };
            self.publish(state, status);
        }
    }

    pub(crate) fn reject(&self) {
        let mut state = self.state.lock().unwrap();
        self.publish(&mut state, RequestStatus::Rejected);
    }

    fn publish(&self, state: &mut RequestState, status: RequestStatus) {
        let mut activity = self.monitor.activity.lock().unwrap();
        match state.phase {
            Phase::Queued => activity.queued -= 1,
            Phase::Active => activity.active -= 1,
            Phase::Finished => return,
        }
        state.phase = Phase::Finished;
        if status == RequestStatus::Done {
            activity.served += 1;
        }
        if activity.recent.len() == RECENT_LIMIT {
            activity.recent.pop_front();
        }
        activity.recent.push_back(RecentRequest {
            finished_at_ms: SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap_or_default()
                .as_millis() as u64,
            status,
            prompt_tokens: state.prompt,
            cached_tokens: state.cached,
            output_tokens: state.output,
            decode_tok_s: state.rate,
            accepted_per_round: state.accepted_per_round,
            solospec: state.solospec,
            ttft_ms: state.first_output_ms,
            duration_ms: self.started.elapsed().as_millis() as u64,
        });
    }
    pub(crate) fn abandon(&self) {
        let mut state = self.state.lock().unwrap();
        if state.phase != Phase::Finished {
            let cancelled = state.cancelled || self.cancelled.load(Relaxed);
            let status = if cancelled && !state.failed && !std::thread::panicking() {
                RequestStatus::Cancelled
            } else {
                RequestStatus::Error
            };
            self.publish(&mut state, status);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn telemetry_ttft_includes_queue_time_for_single_and_multiple_choices() {
        let monitor = Arc::new(Monitor::default());
        for choices in [1, 2] {
            let mut request = monitor.request(choices, Arc::default());
            request.started -= std::time::Duration::from_secs(5);
            request.activate();
            for index in 0..choices {
                request.output(index, Some(1));
                request.finish(index, &Ok(GenerateStats {
                    completion_tokens: 1,
                    ttft_ms: Some(20.0),
                    ..Default::default()
                }));
            }
        }

        let snapshot = monitor.snapshot("fixture");
        assert_eq!(snapshot.recent_requests.len(), 2);
        for request in &snapshot.recent_requests {
            assert!(request.ttft_ms.unwrap() >= 5_000.0, "{request:?}");
        }
    }
}
