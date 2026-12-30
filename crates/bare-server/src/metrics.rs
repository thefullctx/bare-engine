//! Zero-dependency Prometheus metrics (`GET /metrics`, text exposition format 0.0.4).

use std::cell::RefCell;
use std::fmt::Write as _;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use crate::monitor::Monitor;
use crate::power::{EnergyMeter, EnergySample};
use crate::xray::XrayHub;
use crate::{GenerateParams, GenerateStats, InferenceBackend, StreamEvent};

pub const METRICS_CONTENT_TYPE: &str = "text/plain; version=0.0.4; charset=utf-8";

/// Lightweight per-request stage timings (all durations in milliseconds).
///
/// A zero stage means it was not measured for that request (for example a
/// count-only request has no decode stage, or a refusal-guard reply never reached
/// the scheduler). `server_timing()` renders the standard `Server-Timing` header
/// used on non-streaming responses; the same values are aggregated into the
/// Prometheus counters/gauges below.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct RequestTimings {
    /// Time spent reading the request line, headers and body.
    pub parse_ms: f64,
    /// Time between queueing the job and the scheduler admitting it.
    pub queue_ms: f64,
    /// Time from queueing to the first generated token (prefill/TTFT).
    pub ttft_ms: f64,
    /// Time from the first generated token to the final one (decode/stream).
    pub decode_ms: f64,
    /// End-to-end request time.
    pub total_ms: f64,
}

impl RequestTimings {
    /// Renders `Server-Timing: <value>` body (without the header name) using
    /// fixed, machine-readable metric names and millisecond durations.
    pub fn server_timing(&self) -> String {
        let mut out = String::with_capacity(96);
        let mut push = |name: &str, ms: f64| {
            if ms > 0.0 {
                if !out.is_empty() {
                    out.push_str(", ");
                }
                let _ = write!(out, "{name};dur={ms:.2}");
            }
        };
        push("parse", self.parse_ms);
        push("queue", self.queue_ms);
        push("ttft", self.ttft_ms);
        push("decode", self.decode_ms);
        push("total", self.total_ms);
        out
    }
}

thread_local! {
    /// `Server-Timing` header body for the response currently being written on
    /// this connection thread. Reset at the start of every request so values
    /// never leak across requests on a kept-alive connection.
    static SERVER_TIMING: RefCell<String> = const { RefCell::new(String::new()) };
}

/// Sets the `Server-Timing` header body for the response being written now.
pub(crate) fn set_server_timing(value: String) {
    SERVER_TIMING.with(|slot| *slot.borrow_mut() = value);
}

/// The `Server-Timing` header body for the response being written now.
pub(crate) fn server_timing() -> String {
    SERVER_TIMING.with(|slot| slot.borrow().clone())
}

/// A gauge holding an `f64` as its bit pattern.
#[derive(Default)]
struct GaugeF64(AtomicU64);

impl GaugeF64 {
    fn set(&self, v: f64) {
        self.0.store(v.to_bits(), Ordering::Relaxed);
    }
    fn get(&self) -> f64 {
        f64::from_bits(self.0.load(Ordering::Relaxed))
    }
}

/// Snapshot of CUDA VMM demand-paged KV memory accounting for Prometheus exposition.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct VmmMetricsSnapshot {
    pub reserved_virtual_bytes: u64,
    pub committed_physical_bytes: u64,
    pub peak_committed_bytes: u64,
    pub denied_total: u64,
}

#[derive(Default)]
pub struct ServerMetrics {
    pub(crate) monitor: Arc<Monitor>,
    pub(crate) xray: Arc<XrayHub>,
    requests_total: AtomicU64,
    request_errors_total: AtomicU64,
    tokens_generated_total: AtomicU64,
    prompt_tokens_total: AtomicU64,
    prefix_cached_tokens_total: AtomicU64,
    ssd_spills_total: AtomicU64,
    ssd_restores_total: AtomicU64,
    active_requests: AtomicU64,
    prefix_cache_hits_total: AtomicU64,
    prefix_cache_misses_total: AtomicU64,
    refusal_guard_nudges_total: AtomicU64,
    refusal_guard_stops_total: AtomicU64,
    last_decode_tok_s: GaugeF64,
    last_ttft_ms: GaugeF64,
    dspark_accept_rate_pct: GaugeF64,
    solospec_proposed: AtomicU64,
    solospec_accepted: AtomicU64,
    solospec_trees: AtomicU64,
    last_mean_k: GaugeF64,
    /// Stage timings summed across completed requests, in nanoseconds as u64,
    /// plus the number of requests that contributed a timing sample.
    request_timings_total: AtomicU64,
    parse_ns_total: AtomicU64,
    queue_ns_total: AtomicU64,
    prefill_ns_total: AtomicU64,
    decode_ns_total: AtomicU64,
    total_ns_total: AtomicU64,
    last_parse_ms: GaugeF64,
    last_queue_ms: GaugeF64,
    last_prefill_ms: GaugeF64,
    last_decode_ms: GaugeF64,
    last_total_ms: GaugeF64,
    vmm_reserved_virtual_bytes: AtomicU64,
    vmm_committed_physical_bytes: AtomicU64,
    vmm_peak_committed_bytes: AtomicU64,
    vmm_denied_total: AtomicU64,
    /// Jobs inside the current `run_batch`. Decode energy is reported only while this stays at 1.
    pub(crate) generations: GenerationGate,
    energy_meter: Mutex<Option<Arc<dyn EnergyMeter>>>,
}

/// Active-generation counter plus an epoch that moves on every enter and leave.
///
/// A decode that sees `active != 1`, or an epoch change between its first output and
/// finish, shared the GPU with another job. Those requests omit per-request joules.
#[derive(Default)]
pub(crate) struct GenerationGate {
    active: AtomicUsize,
    epoch: AtomicU64,
}

#[derive(Clone, Copy)]
pub(crate) struct OverlapStamp {
    pub(crate) active: usize,
    pub(crate) epoch: u64,
}

pub(crate) struct GenerationGuard<'a> {
    gate: &'a GenerationGate,
    count: usize,
}

impl GenerationGate {
    pub(crate) fn enter_many(&self, count: usize) -> GenerationGuard<'_> {
        if count > 0 {
            self.active.fetch_add(count, Ordering::SeqCst);
            self.epoch.fetch_add(1, Ordering::SeqCst);
        }
        GenerationGuard { gate: self, count }
    }

    pub(crate) fn stamp(&self) -> OverlapStamp {
        loop {
            let epoch = self.epoch.load(Ordering::SeqCst);
            let active = self.active.load(Ordering::SeqCst);
            if self.epoch.load(Ordering::SeqCst) == epoch {
                return OverlapStamp { active, epoch };
            }
        }
    }

    pub(crate) fn overlapped(&self, stamp: OverlapStamp) -> bool {
        let now = self.stamp();
        stamp.active != 1 || now.active != 1 || stamp.epoch != now.epoch
    }
}

impl Drop for GenerationGuard<'_> {
    fn drop(&mut self) {
        if self.count == 0 {
            return;
        }
        self.gate.active.fetch_sub(self.count, Ordering::SeqCst);
        self.gate.epoch.fetch_add(1, Ordering::SeqCst);
    }
}

pub(crate) struct ActiveRequests<'a> {
    gauge: &'a AtomicU64,
    count: u64,
}

impl Drop for ActiveRequests<'_> {
    fn drop(&mut self) {
        self.gauge.fetch_sub(self.count, Ordering::Relaxed);
    }
}

impl ServerMetrics {
    pub(crate) fn active(&self, count: usize) -> ActiveRequests<'_> {
        let count = count as u64;
        self.active_requests.fetch_add(count, Ordering::Relaxed);
        ActiveRequests { gauge: &self.active_requests, count }
    }

    pub fn new() -> Self {
        Self::default()
    }

    pub(crate) fn set_energy_meter(&self, meter: Arc<dyn EnergyMeter>) {
        *self.energy_meter.lock().unwrap() = Some(meter);
    }

    pub(crate) fn sample_energy(&self) -> Option<EnergySample> {
        if let Some(meter) = self.energy_meter.lock().unwrap().clone() {
            return meter.read();
        }
        self.monitor.sample_gpu_energy()
    }

    pub(crate) fn integrate_energy(&self, t0: Instant, t1: Instant) -> Option<f64> {
        if let Some(meter) = self.energy_meter.lock().unwrap().clone() {
            return meter.trapezoid_joules(t0, t1);
        }
        self.monitor.integrate_gpu_joules(t0, t1)
    }

    /// Records an asynchronous / post-response `.bssd` L2 spill completed after `[DONE]`.
    pub fn record_ssd_spill(&self) {
        self.ssd_spills_total.fetch_add(1, Ordering::Relaxed);
    }

    pub fn set_vmm_stats(&self, snap: VmmMetricsSnapshot) {
        self.vmm_reserved_virtual_bytes.store(snap.reserved_virtual_bytes, Ordering::Relaxed);
        self.vmm_committed_physical_bytes.store(snap.committed_physical_bytes, Ordering::Relaxed);
        self.vmm_peak_committed_bytes.store(snap.peak_committed_bytes, Ordering::Relaxed);
        self.vmm_denied_total.store(snap.denied_total, Ordering::Relaxed);
    }

    pub fn vmm_stats(&self) -> VmmMetricsSnapshot {
        VmmMetricsSnapshot {
            reserved_virtual_bytes: self.vmm_reserved_virtual_bytes.load(Ordering::Relaxed),
            committed_physical_bytes: self.vmm_committed_physical_bytes.load(Ordering::Relaxed),
            peak_committed_bytes: self.vmm_peak_committed_bytes.load(Ordering::Relaxed),
            denied_total: self.vmm_denied_total.load(Ordering::Relaxed),
        }
    }

    /// Records one finished generation request.
    pub fn record(&self, res: &Result<GenerateStats, String>) {
        self.requests_total.fetch_add(1, Ordering::Relaxed);
        let s = match res {
            Ok(s) => s,
            Err(_) => {
                self.request_errors_total.fetch_add(1, Ordering::Relaxed);
                return;
            }
        };
        self.tokens_generated_total.fetch_add(s.completion_tokens as u64, Ordering::Relaxed);
        self.prompt_tokens_total.fetch_add(s.prompt_tokens as u64, Ordering::Relaxed);
        self.prefix_cached_tokens_total.fetch_add(s.cached_tokens as u64, Ordering::Relaxed);
        self.ssd_spills_total.fetch_add(u64::from(s.ssd_spilled), Ordering::Relaxed);
        self.ssd_restores_total.fetch_add(u64::from(s.ssd_restored), Ordering::Relaxed);
        match s.prefix_cache_hit {
            Some(true) => self.prefix_cache_hits_total.fetch_add(1, Ordering::Relaxed),
            Some(false) => self.prefix_cache_misses_total.fetch_add(1, Ordering::Relaxed),
            None => 0,
        };
        if let Some(v) = s.decode_tok_s {
            self.last_decode_tok_s.set(v);
        }
        if let Some(v) = s.ttft_ms {
            self.last_ttft_ms.set(v);
        }
        if let Some(v) = s.accept_rate_pct {
            self.dspark_accept_rate_pct.set(v);
        }
        if let Some(counts) = s.solospec {
            self.solospec_proposed.fetch_add(counts.proposed as u64, Ordering::Relaxed);
            self.solospec_accepted.fetch_add(counts.accepted as u64, Ordering::Relaxed);
            self.solospec_trees.fetch_add(counts.trees as u64, Ordering::Relaxed);
        }
        if let Some(v) = s.mean_k {
            self.last_mean_k.set(v);
        }
    }

    pub(crate) fn record_refusal_guard(&self, stopped: bool) {
        let counter = if stopped { &self.refusal_guard_stops_total } else { &self.refusal_guard_nudges_total };
        counter.fetch_add(1, Ordering::Relaxed);
    }

    /// Aggregates one completed request's stage timings. Durations are stored as
    /// integer nanoseconds so the Prometheus sums stay monotonic and exact.
    pub(crate) fn record_stages(&self, t: &RequestTimings) {
        let ns = |ms: f64| (ms.max(0.0) * 1_000_000.0) as u64;
        self.request_timings_total.fetch_add(1, Ordering::Relaxed);
        self.parse_ns_total.fetch_add(ns(t.parse_ms), Ordering::Relaxed);
        self.queue_ns_total.fetch_add(ns(t.queue_ms), Ordering::Relaxed);
        self.prefill_ns_total.fetch_add(ns(t.ttft_ms), Ordering::Relaxed);
        self.decode_ns_total.fetch_add(ns(t.decode_ms), Ordering::Relaxed);
        self.total_ns_total.fetch_add(ns(t.total_ms), Ordering::Relaxed);
        self.last_parse_ms.set(t.parse_ms);
        self.last_queue_ms.set(t.queue_ms);
        self.last_prefill_ms.set(t.ttft_ms);
        self.last_decode_ms.set(t.decode_ms);
        self.last_total_ms.set(t.total_ms);
    }

    /// Renders the Prometheus text exposition, reading `MemAvailable` live.
    pub fn render(&self) -> String {
        self.render_with_mem(read_mem_available_bytes())
    }

    pub fn render_with_mem(&self, mem_available: Option<u64>) -> String {
        let mut out = String::with_capacity(2048);
        let load = |a: &AtomicU64| a.load(Ordering::Relaxed);
        let mut counter = |name: &str, help: &str, v: u64| {
            let _ = write!(out, "# HELP {name} {help}\n# TYPE {name} counter\n{name} {v}\n");
        };
        counter("bare_requests_total", "Generation requests processed.", load(&self.requests_total));
        counter("bare_solospec_proposed_nodes_total", "SoloSpec draft nodes including siblings.", load(&self.solospec_proposed));
        counter("bare_solospec_accepted_nodes_total", "SoloSpec nodes accepted by the target.", load(&self.solospec_accepted));
        counter("bare_solospec_trees_total", "SoloSpec trees verified.", load(&self.solospec_trees));
        counter("bare_request_errors_total", "Generation requests that failed.", load(&self.request_errors_total));
        counter("bare_tokens_generated_total", "Completion tokens generated.", load(&self.tokens_generated_total));
        counter("bare_prompt_tokens_total", "Prompt tokens received.", load(&self.prompt_tokens_total));
        counter("bare_prefix_cached_tokens_total", "Prompt tokens served from a cached prefix.", load(&self.prefix_cached_tokens_total));
        counter("bare_ssd_spills_total", "Generations that wrote a prefix to SSD.", load(&self.ssd_spills_total));
        counter("bare_ssd_restores_total", "Generations that restored a prefix from SSD.", load(&self.ssd_restores_total));
        counter("bare_prefix_cache_hits_total", "Requests that reused a cached KV prefix.", load(&self.prefix_cache_hits_total));
        counter("bare_prefix_cache_misses_total", "Requests that found no reusable KV prefix.", load(&self.prefix_cache_misses_total));
        counter("bare_refusal_guard_nudges_total", "Requests nudged after repeated tool refusals.", load(&self.refusal_guard_nudges_total));
        counter("bare_refusal_guard_stops_total", "Requests stopped after repeated tool refusals.", load(&self.refusal_guard_stops_total));
        counter("bare_request_timings_total", "Completed requests with stage timing samples.", load(&self.request_timings_total));
        let mut counter_f64 = |name: &str, help: &str, v: f64| {
            let _ = write!(out, "# HELP {name} {help}\n# TYPE {name} counter\n{name} {}\n", fmt_f64(v));
        };
        let ms = |ns: &AtomicU64| load(ns) as f64 / 1_000_000.0;
        counter_f64("bare_request_parse_ms_total", "Total request parse time in milliseconds.", ms(&self.parse_ns_total));
        counter_f64("bare_request_queue_ms_total", "Total scheduler queue wait in milliseconds.", ms(&self.queue_ns_total));
        counter_f64("bare_request_prefill_ms_total", "Total time to first token in milliseconds.", ms(&self.prefill_ns_total));
        counter_f64("bare_request_decode_ms_total", "Total decode/stream time in milliseconds.", ms(&self.decode_ns_total));
        counter_f64("bare_request_total_ms_total", "Total end-to-end request time in milliseconds.", ms(&self.total_ns_total));
        let mut gauge = |name: &str, help: &str, v: f64| {
            let _ = write!(out, "# HELP {name} {help}\n# TYPE {name} gauge\n{name} {}\n", fmt_f64(v));
        };
        gauge("bare_active_requests", "Requests running on the inference worker.", load(&self.active_requests) as f64);
        gauge("bare_last_decode_tok_s", "Decode throughput of the last request (tokens/s).", self.last_decode_tok_s.get());
        gauge("bare_last_ttft_ms", "Time to first token of the last request (ms).", self.last_ttft_ms.get());
        gauge("bare_dspark_accept_rate_pct", "DSpark draft acceptance of the last speculative request (%).", self.dspark_accept_rate_pct.get());
        gauge("bare_last_mean_k", "Mean speculative draft length of the last request.", self.last_mean_k.get());
        gauge("bare_last_parse_ms", "Parse time of the last request (ms).", self.last_parse_ms.get());
        gauge("bare_last_queue_ms", "Scheduler queue wait of the last request (ms).", self.last_queue_ms.get());
        gauge("bare_last_prefill_ms", "Time to first token of the last request (ms).", self.last_prefill_ms.get());
        gauge("bare_last_decode_ms", "Decode/stream time of the last request (ms).", self.last_decode_ms.get());
        gauge("bare_last_total_ms", "End-to-end time of the last request (ms).", self.last_total_ms.get());
        if let Some(m) = mem_available {
            gauge("bare_mem_available_bytes", "Host MemAvailable from /proc/meminfo (bytes).", m as f64);
        }
        gauge("bare_vmm_reserved_virtual_bytes", "Virtual address space reserved for CUDA VMM KV slabs (bytes).", load(&self.vmm_reserved_virtual_bytes) as f64);
        gauge("bare_vmm_committed_physical_bytes", "Physical unified memory currently committed to CUDA VMM KV slabs (bytes).", load(&self.vmm_committed_physical_bytes) as f64);
        gauge("bare_vmm_peak_committed_bytes", "Peak physical unified memory committed to CUDA VMM KV slabs (bytes).", load(&self.vmm_peak_committed_bytes) as f64);
        // `counter` is redefined here: the first closure's borrow of `out` ends
        // at its last use above, so this one can capture `out` again.
        let mut counter = |name: &str, help: &str, v: u64| {
            let _ = write!(out, "# HELP {name} {help}\n# TYPE {name} counter\n{name} {v}\n");
        };
        counter("bare_vmm_denied_total", "CUDA VMM commit requests denied by budget or headroom limits.", load(&self.vmm_denied_total));
        out
    }
}

/// Prometheus floats: plain decimal, `NaN`/`+Inf`/`-Inf` spelled out.
fn fmt_f64(v: f64) -> String {
    if v.is_nan() {
        String::from("NaN")
    } else if v.is_infinite() {
        String::from(if v > 0.0 { "+Inf" } else { "-Inf" })
    } else if v == v.trunc() && v.abs() < 1e15 {
        format!("{}", v as i64)
    } else {
        format!("{v}")
    }
}

pub fn read_mem_available_bytes() -> Option<u64> {
    let text = std::fs::read_to_string("/proc/meminfo").ok()?;
    parse_mem_available(&text)
}

fn parse_mem_available(text: &str) -> Option<u64> {
    parse_meminfo_bytes(text, "MemAvailable:")
}

pub(crate) fn parse_meminfo_bytes(text: &str, key: &str) -> Option<u64> {
    let value = text.lines().find_map(|line| line.strip_prefix(key))?;
    let kb: u64 = value.split_whitespace().next()?.parse().ok()?;
    kb.checked_mul(1024)
}

/// Forwards to a backend and records each request's stats.
pub struct MetricsBackend<
    'a,
    B: InferenceBackend + ?Sized = dyn InferenceBackend + 'a,
> {
    pub inner: &'a mut B,
    pub metrics: &'a ServerMetrics,
}

impl<B: InferenceBackend + ?Sized> MetricsBackend<'_, B> {
    fn record(&self, res: Result<GenerateStats, String>) -> Result<GenerateStats, String> {
        self.metrics.record(&res);
        res
    }
}

macro_rules! forward_metrics_backend {
    () => {
        fn solospec_loaded(&self) -> bool {
            self.inner.solospec_loaded()
        }

        fn max_seq_len(&self) -> Option<usize> {
            self.inner.max_seq_len()
        }

        fn model_id(&self) -> &str {
            self.inner.model_id()
        }

        fn request_validator(&self) -> crate::RequestValidator {
            self.inner.request_validator()
        }

        fn listed_models(&self) -> Vec<crate::ServedModelInfo> {
            self.inner.listed_models()
        }

        fn resolve_requested_model(&self, requested: Option<&str>) -> Result<String, String> {
            self.inner.resolve_requested_model(requested)
        }

        fn worker_start(&mut self) {
            self.inner.worker_start();
        }

        fn after_turn(&mut self) -> bool {
            self.inner.after_turn()
        }

        fn set_prefill_counter(&mut self, counter: Arc<AtomicU64>) {
            self.inner.set_prefill_counter(counter);
        }

        fn set_xray_active(&mut self, active: Arc<AtomicUsize>) {
            self.inner.set_xray_active(active);
        }

        fn reports_xray(&self) -> bool {
            self.inner.reports_xray()
        }

        fn multimodal_rejection(&self) -> Option<&'static str> {
            self.inner.multimodal_rejection()
        }

        fn uses_ordered_chat(&self) -> bool {
            self.inner.uses_ordered_chat()
        }

        fn count_wire_tokens(
            &mut self,
            params: &GenerateParams,
            wire: Option<&crate::WireChat>,
        ) -> Result<usize, String> {
            self.inner.count_wire_tokens(params, wire)
        }

        fn generate_wire_stream(
            &mut self,
            params: &GenerateParams,
            wire: Option<&crate::WireChat>,
            on_event: &mut dyn FnMut(StreamEvent) -> bool,
        ) -> Result<GenerateStats, String> {
            let res = self.inner.generate_wire_stream(params, wire, on_event);
            self.record(res)
        }

        fn count_tokens_validator(&self) -> Option<crate::RequestValidator> {
            self.inner.count_tokens_validator()
        }

        fn count_tokens(&mut self, params: &GenerateParams) -> Result<usize, String> {
            self.inner.count_tokens(params)
        }

        fn generate_stream(
            &mut self,
            params: &GenerateParams,
            on_event: &mut dyn FnMut(StreamEvent) -> bool,
        ) -> Result<GenerateStats, String> {
            let res = self.inner.generate_stream(params, on_event);
            self.record(res)
        }

        fn generate_cancellable(
            &mut self,
            params: &GenerateParams,
            cancelled: &dyn Fn() -> bool,
            on_event: &mut dyn FnMut(StreamEvent) -> bool,
        ) -> Result<GenerateStats, String> {
            let res = self.inner.generate_cancellable(params, cancelled, on_event);
            self.record(res)
        }
    };
}

impl<'a> InferenceBackend for MetricsBackend<'a, dyn InferenceBackend + 'a> {
    forward_metrics_backend!();
}

impl<B: InferenceBackend> InferenceBackend for MetricsBackend<'_, B> {
    forward_metrics_backend!();

    fn strict_text_api() -> bool {
        B::strict_text_api()
    }

    fn supports_tools() -> bool {
        B::supports_tools()
    }

    fn default_reasoning_effort() -> Option<f32> {
        B::default_reasoning_effort()
    }

    fn validate_response_format(format: &crate::ResponseFormat) -> Result<(), String> {
        B::validate_response_format(format)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(Default)]
    struct ParityBackend {
        worker_starts: usize,
        after_turns: usize,
        prefill_counter: Option<std::sync::Arc<std::sync::atomic::AtomicU64>>,
        xray_active: Option<std::sync::Arc<std::sync::atomic::AtomicUsize>>,
    }

    impl InferenceBackend for ParityBackend {
        fn strict_text_api() -> bool {
            true
        }

        fn default_reasoning_effort() -> Option<f32> {
            Some(0.42)
        }

        fn validate_response_format(_format: &crate::ResponseFormat) -> Result<(), String> {
            Err("inner response format".into())
        }

        fn model_id(&self) -> &str {
            "parity"
        }

        fn generate_stream(
            &mut self,
            _params: &GenerateParams,
            _on_event: &mut dyn FnMut(StreamEvent) -> bool,
        ) -> Result<GenerateStats, String> {
            Ok(GenerateStats { completion_tokens: 1, ..Default::default() })
        }

        fn uses_ordered_chat(&self) -> bool {
            true
        }

        fn reports_xray(&self) -> bool {
            true
        }

        fn multimodal_rejection(&self) -> Option<&'static str> {
            Some("parity rejection")
        }

        fn request_validator(&self) -> crate::RequestValidator {
            std::sync::Arc::new(|params| {
                params.prompt = "validated".into();
                Ok(())
            })
        }

        fn count_tokens_validator(&self) -> Option<crate::RequestValidator> {
            Some(std::sync::Arc::new(|_| Ok(())))
        }

        fn listed_models(&self) -> Vec<crate::ServedModelInfo> {
            vec![crate::ServedModelInfo {
                id: "inner-catalog".into(),
                root: None,
                parent: None,
            }]
        }

        fn resolve_requested_model(&self, _requested: Option<&str>) -> Result<String, String> {
            Ok("inner-resolved".into())
        }

        fn set_prefill_counter(
            &mut self,
            counter: std::sync::Arc<std::sync::atomic::AtomicU64>,
        ) {
            self.prefill_counter = Some(counter);
        }

        fn set_xray_active(&mut self, active: std::sync::Arc<std::sync::atomic::AtomicUsize>) {
            self.xray_active = Some(active);
        }

        fn worker_start(&mut self) {
            self.worker_starts += 1;
        }

        fn after_turn(&mut self) -> bool {
            self.after_turns += 1;
            true
        }

        fn count_tokens(&mut self, _params: &GenerateParams) -> Result<usize, String> {
            Ok(41)
        }

        fn count_wire_tokens(
            &mut self,
            _params: &GenerateParams,
            _wire: Option<&crate::WireChat>,
        ) -> Result<usize, String> {
            Ok(42)
        }

        fn generate_wire_stream(
            &mut self,
            _params: &GenerateParams,
            _wire: Option<&crate::WireChat>,
            _on_event: &mut dyn FnMut(StreamEvent) -> bool,
        ) -> Result<GenerateStats, String> {
            Ok(GenerateStats { completion_tokens: 2, ..Default::default() })
        }

        fn generate_cancellable(
            &mut self,
            _params: &GenerateParams,
            cancelled: &dyn Fn() -> bool,
            _on_event: &mut dyn FnMut(StreamEvent) -> bool,
        ) -> Result<GenerateStats, String> {
            assert!(cancelled());
            Ok(GenerateStats { completion_tokens: 4, ..Default::default() })
        }
    }

    #[test]
    fn metrics_backend_forwards_capabilities_and_records_every_generation_path() {
        let metrics = ServerMetrics::new();
        let mut inner = ParityBackend::default();
        {
            let inner: &mut dyn InferenceBackend = &mut inner;
            let mut wrapped = MetricsBackend { inner, metrics: &metrics };
            assert!(wrapped.uses_ordered_chat());
            assert!(wrapped.reports_xray());
            assert_eq!(wrapped.multimodal_rejection(), Some("parity rejection"));
            assert_eq!(wrapped.listed_models()[0].id, "inner-catalog");
            assert_eq!(
                wrapped.resolve_requested_model(Some("requested")).unwrap(),
                "inner-resolved"
            );

            let mut params = GenerateParams::default();
            wrapped.request_validator()(&mut params).unwrap();
            assert_eq!(params.prompt, "validated");
            assert!(wrapped.count_tokens_validator().is_some());
            assert_eq!(wrapped.count_tokens(&params).unwrap(), 41);
            assert_eq!(wrapped.count_wire_tokens(&params, None).unwrap(), 42);

            wrapped.set_prefill_counter(std::sync::Arc::new(
                std::sync::atomic::AtomicU64::new(0),
            ));
            wrapped.set_xray_active(std::sync::Arc::new(
                std::sync::atomic::AtomicUsize::new(0),
            ));
            wrapped.worker_start();
            assert!(wrapped.after_turn());
            let mut emit = |_| true;
            wrapped.generate_stream(&params, &mut emit).unwrap();
            wrapped.generate_wire_stream(&params, None, &mut emit).unwrap();
            wrapped.generate_cancellable(&params, &|| true, &mut emit).unwrap();
        }
        assert_eq!(inner.worker_starts, 1);
        assert_eq!(inner.after_turns, 1);
        assert!(inner.prefill_counter.is_some());
        assert!(inner.xray_active.is_some());
        assert_eq!(
            metrics.requests_total.load(std::sync::atomic::Ordering::Relaxed),
            3
        );
        assert_eq!(
            metrics.tokens_generated_total.load(std::sync::atomic::Ordering::Relaxed),
            7
        );
    }

    struct NoToolsBackend;

    impl InferenceBackend for NoToolsBackend {
        fn supports_tools() -> bool {
            false
        }

        fn model_id(&self) -> &str {
            "no-tools"
        }

        fn count_tokens(&mut self, _: &GenerateParams) -> Result<usize, String> {
            Ok(0)
        }

        fn generate_stream(
            &mut self,
            _: &GenerateParams,
            _: &mut dyn FnMut(StreamEvent) -> bool,
        ) -> Result<GenerateStats, String> {
            Ok(GenerateStats::default())
        }
    }

    #[test]
    fn sized_metrics_backend_forwards_associated_capabilities() {
        assert!(!<MetricsBackend<'_, NoToolsBackend> as InferenceBackend>::supports_tools());
        assert!(<MetricsBackend<'_, ParityBackend> as InferenceBackend>::supports_tools());
        assert!(<MetricsBackend<'_, ParityBackend> as InferenceBackend>::strict_text_api());
        assert_eq!(
            <MetricsBackend<'_, ParityBackend> as InferenceBackend>::default_reasoning_effort(),
            Some(0.42)
        );
        assert_eq!(
            <MetricsBackend<'_, ParityBackend> as InferenceBackend>::validate_response_format(
                &crate::ResponseFormat::Text,
            ),
            Err("inner response format".into())
        );
    }

    /// Minimal Prometheus text-format checker: every sample belongs to a declared
    /// family, HELP precedes TYPE, names are legal and values parse as floats.
    fn validate_prometheus(text: &str) -> Vec<(String, f64)> {
        let legal = |n: &str| {
            !n.is_empty()
                && n.chars().next().is_some_and(|c| c.is_ascii_alphabetic() || c == '_' || c == ':')
                && n.chars().all(|c| c.is_ascii_alphanumeric() || c == '_' || c == ':')
        };
        let mut typed: Vec<(String, String)> = Vec::new();
        let mut last_help: Option<String> = None;
        let mut samples = Vec::new();
        assert!(text.ends_with('\n'), "exposition must end with a newline");
        for line in text.lines() {
            if let Some(rest) = line.strip_prefix("# HELP ") {
                let name = rest.split(' ').next().unwrap();
                assert!(legal(name), "bad HELP name {name}");
                last_help = Some(name.to_string());
            } else if let Some(rest) = line.strip_prefix("# TYPE ") {
                let mut it = rest.split(' ');
                let (name, kind) = (it.next().unwrap(), it.next().unwrap());
                assert_eq!(last_help.as_deref(), Some(name), "TYPE {name} must follow its HELP");
                assert!(matches!(kind, "counter" | "gauge"), "bad TYPE {kind}");
                assert!(!typed.iter().any(|(n, _)| n == name), "duplicate family {name}");
                typed.push((name.to_string(), kind.to_string()));
            } else {
                let mut it = line.split(' ');
                let (name, value) = (it.next().unwrap(), it.next().expect("sample needs a value"));
                assert!(it.next().is_none(), "unexpected tokens in {line}");
                let (fam, kind) = typed.last().expect("sample before TYPE");
                assert_eq!(name, fam, "sample {name} outside its family");
                let v: f64 = match value {
                    "NaN" => f64::NAN,
                    "+Inf" => f64::INFINITY,
                    "-Inf" => f64::NEG_INFINITY,
                    other => other.parse().unwrap_or_else(|_| panic!("bad value {other}")),
                };
                if kind == "counter" {
                    assert!(name.ends_with("_total") && v >= 0.0, "counter {name}");
                }
                samples.push((name.to_string(), v));
            }
        }
        samples
    }

    #[test]
    fn solospec_has_separate_node_and_tree_counters() {
        let text = ServerMetrics::new().render_with_mem(None);
        for name in ["proposed_nodes", "accepted_nodes", "trees"] {
            assert!(text.contains(&format!("bare_solospec_{name}_total 0\n")));
        }
    }

    #[test]
    fn renders_valid_prometheus_text() {
        let m = ServerMetrics::new();
        m.record(&Ok(GenerateStats {
            prompt_tokens: 2103,
            cached_tokens: 18,
            ssd_spilled: true,
            ssd_restored: true,
            completion_tokens: 512,
            finish_reason: String::from("length"),
            stop_sequence: None,
            ttft_ms: Some(5848.75),
            decode_tok_s: Some(73.74),
            accept_rate_pct: Some(86.1),
            mean_k: Some(6.91),
            accepted_per_round: Some(5.95),
            prefix_cache_hit: Some(false),
            reasoning_tokens: Some(37),
            solospec: None,
        }));
        m.record(&Ok(GenerateStats {
            prompt_tokens: 40,
            completion_tokens: 8,
            prefix_cache_hit: Some(true),
            ..Default::default()
        }));
        m.record(&Err(String::from("boom")));
        m.record_refusal_guard(false);
        m.record_refusal_guard(false);
        m.record_refusal_guard(true);

        let active = m.active(2);
        let text = m.render_with_mem(Some(46 * 1024 * 1024 * 1024));
        let samples = validate_prometheus(&text);
        let get = |n: &str| samples.iter().find(|(k, _)| k == n).map(|(_, v)| *v).unwrap();
        assert_eq!(get("bare_requests_total"), 3.0);
        assert_eq!(get("bare_prefix_cached_tokens_total"), 18.0);
        assert_eq!(get("bare_ssd_spills_total"), 1.0);
        assert_eq!(get("bare_ssd_restores_total"), 1.0);
        assert_eq!(get("bare_active_requests"), 2.0);
        drop(active);
        assert!(m.render().contains("bare_active_requests 0\n"));
        assert_eq!(get("bare_request_errors_total"), 1.0);
        assert_eq!(get("bare_refusal_guard_nudges_total"), 2.0);
        assert_eq!(get("bare_refusal_guard_stops_total"), 1.0);
        assert_eq!(get("bare_tokens_generated_total"), 520.0);
        assert_eq!(get("bare_prompt_tokens_total"), 2143.0);
        assert_eq!(get("bare_prefix_cache_hits_total"), 1.0);
        assert_eq!(get("bare_prefix_cache_misses_total"), 1.0);
        assert_eq!(get("bare_last_decode_tok_s"), 73.74);
        assert_eq!(get("bare_last_ttft_ms"), 5848.75);
        assert_eq!(get("bare_dspark_accept_rate_pct"), 86.1);
        assert_eq!(get("bare_last_mean_k"), 6.91);
        assert_eq!(get("bare_mem_available_bytes"), 46.0 * 1024.0 * 1024.0 * 1024.0);
        // Live render also works and stays valid.
        validate_prometheus(&m.render());
    }

    #[test]
    fn parses_mem_available() {
        let sample = "MemTotal:       126877696 kB\nMemAvailable:   40894464 kB\n";
        assert_eq!(parse_mem_available(sample), Some(40_894_464 * 1024));
        assert_eq!(parse_mem_available("MemTotal: 1 kB\n"), None);
    }

    #[test]
    fn renders_request_stage_timings() {
        let t = RequestTimings {
            parse_ms: 0.5,
            queue_ms: 1.25,
            ttft_ms: 12.75,
            decode_ms: 30.0,
            total_ms: 44.5,
        };
        assert_eq!(
            t.server_timing(),
            "parse;dur=0.50, queue;dur=1.25, ttft;dur=12.75, decode;dur=30.00, total;dur=44.50"
        );
        assert_eq!(RequestTimings::default().server_timing(), "");
        assert_eq!(
            RequestTimings { parse_ms: 2.0, total_ms: 3.0, ..Default::default() }.server_timing(),
            "parse;dur=2.00, total;dur=3.00"
        );

        let m = ServerMetrics::new();
        m.record_stages(&t);
        m.record_stages(&RequestTimings { parse_ms: 1.0, total_ms: 2.0, ..Default::default() });
        let samples = validate_prometheus(&m.render_with_mem(None));
        let get = |n: &str| samples.iter().find(|(k, _)| k == n).map(|(_, v)| *v).unwrap();
        assert_eq!(get("bare_request_timings_total"), 2.0);
        assert_eq!(get("bare_request_parse_ms_total"), 1.5);
        assert_eq!(get("bare_request_queue_ms_total"), 1.25);
        assert_eq!(get("bare_request_prefill_ms_total"), 12.75);
        assert_eq!(get("bare_request_decode_ms_total"), 30.0);
        assert_eq!(get("bare_request_total_ms_total"), 46.5);
        assert_eq!(get("bare_last_parse_ms"), 1.0);
        assert_eq!(get("bare_last_total_ms"), 2.0);
    }

    /// The `Server-Timing` header is per connection thread; verify it round-trips.
    #[test]
    fn server_timing_header_round_trips() {
        assert_eq!(server_timing(), "");
        set_server_timing("parse;dur=1.00".into());
        assert_eq!(server_timing(), "parse;dur=1.00");
        set_server_timing(String::new());
        assert_eq!(server_timing(), "");
    }

    #[test]
    fn vmm_metrics_default_to_zero_and_render_valid_prometheus() {
        let m = ServerMetrics::new();
        assert_eq!(m.vmm_stats(), VmmMetricsSnapshot::default());
        let samples = validate_prometheus(&m.render_with_mem(None));
        let get = |n: &str| samples.iter().find(|(k, _)| k == n).map(|(_, v)| *v).unwrap();
        assert_eq!(get("bare_vmm_reserved_virtual_bytes"), 0.0);
        assert_eq!(get("bare_vmm_committed_physical_bytes"), 0.0);
        assert_eq!(get("bare_vmm_peak_committed_bytes"), 0.0);
        assert_eq!(get("bare_vmm_denied_total"), 0.0);
    }

    #[test]
    fn vmm_metrics_roundtrip_and_render_updated_values() {
        let m = ServerMetrics::new();
        let snap = VmmMetricsSnapshot {
            reserved_virtual_bytes: 1_073_741_824,
            committed_physical_bytes: 268_435_456,
            peak_committed_bytes: 536_870_912,
            denied_total: 3,
        };
        m.set_vmm_stats(snap);
        assert_eq!(m.vmm_stats(), snap);
        let samples = validate_prometheus(&m.render_with_mem(None));
        let get = |n: &str| samples.iter().find(|(k, _)| k == n).map(|(_, v)| *v).unwrap();
        assert_eq!(get("bare_vmm_reserved_virtual_bytes"), 1_073_741_824.0);
        assert_eq!(get("bare_vmm_committed_physical_bytes"), 268_435_456.0);
        assert_eq!(get("bare_vmm_peak_committed_bytes"), 536_870_912.0);
        assert_eq!(get("bare_vmm_denied_total"), 3.0);
    }

    #[test]
    fn vmm_metrics_overwrite_tracks_shrink_while_peak_can_stay_high() {
        let m = ServerMetrics::new();
        m.set_vmm_stats(VmmMetricsSnapshot {
            reserved_virtual_bytes: 1_000,
            committed_physical_bytes: 100,
            peak_committed_bytes: 100,
            denied_total: 0,
        });
        m.set_vmm_stats(VmmMetricsSnapshot {
            reserved_virtual_bytes: 1_000,
            committed_physical_bytes: 40,
            peak_committed_bytes: 100,
            denied_total: 1,
        });
        assert_eq!(
            m.vmm_stats(),
            VmmMetricsSnapshot {
                reserved_virtual_bytes: 1_000,
                committed_physical_bytes: 40,
                peak_committed_bytes: 100,
                denied_total: 1,
            }
        );
        let samples = validate_prometheus(&m.render_with_mem(None));
        let get = |n: &str| samples.iter().find(|(k, _)| k == n).map(|(_, v)| *v).unwrap();
        assert_eq!(get("bare_vmm_committed_physical_bytes"), 40.0);
        assert_eq!(get("bare_vmm_peak_committed_bytes"), 100.0);
        assert_eq!(get("bare_vmm_denied_total"), 1.0);
    }
}
