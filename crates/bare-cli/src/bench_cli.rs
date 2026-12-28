//! Human-readable `bare bench` report, styled after `bare monitor`.

use std::collections::HashSet;
use std::io::{self, BufRead, BufReader, IsTerminal, Read};
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use bare_runtime::mem_guard::HostMemInfo;
use bare_server::monitor::{MonitorSnapshot, MONITOR_PATH};
use bare_server::SoloSpecStats;
use serde_json::{json, Value};

use crate::chat_cli::{next_sse_payload, HttpConnection, DEFAULT_URL};
use crate::monitor_cli::{self, duration, MonitorTarget, PROBE_TIMEOUT};
use crate::theme::{self, Ink, Row, Tone, ACCENT, ACCENT_BOLD, FG, MUTED, RULE, STRONG, WARN};

pub(crate) const HTTP_DEFAULT_TOKENS: usize = 256;
pub(crate) const HTTP_CODE_PROMPT: &str = "Write a clean, self-contained Rust implementation of a binary search tree and an LRU cache backed by a Vec arena, including insert, get, and unit tests. Output Rust code only, no prose.";
pub(crate) const HTTP_PROSE_PROMPT: &str = "Write a detailed, technically grounded essay explaining how unified CPU-GPU memory architectures, speculative decoding, and paged KV caches work together in modern LLM inference engines.";

const GIB: f64 = (1_u64 << 30) as f64;
const PREFILL_2K_BLOCKS: usize = 21;

static BENCH_NONCE_SEQ: AtomicU64 = AtomicU64::new(1);

#[derive(Clone, Copy)]
pub(crate) struct Presentation {
    pub json: bool,
    pub no_color: bool,
}

#[derive(Clone)]
pub(crate) struct HttpBench {
    pub url: String,
    pub api_key: Option<String>,
    pub model: Option<String>,
    /// `None` runs the default 3-workload suite (`Prefill 2K`, `Code`, `Prose`).
    pub prompt: Option<String>,
    /// Non-empty enables the cold `--ctx` sweep (one row per exact token target).
    pub ctx_sizes: Vec<usize>,
    /// Optional explicit context limit; otherwise detected from telemetry / `config.json`.
    pub max_ctx: Option<usize>,
    pub tokens: usize,
    pub warmup: usize,
    pub iters: usize,
    pub reasoning_effort: Option<String>,
    pub json: bool,
    /// When set, pretty-printed JSON is written here instead of a stdout JSON line.
    pub json_out: Option<String>,
}

impl HttpBench {
    fn effort(&self, models: &Value) -> Option<&str> {
        // Keep the historical benchmark default unless the backend advertises
        // its own. In that case omit the field so the server applies it.
        self.reasoning_effort.as_deref().or_else(|| {
            (!models["default_reasoning_effort"].is_number()).then_some("off")
        })
    }
}

/// Report provenance printed in the header of every `bare bench` report.
#[derive(Clone, Debug)]
pub(crate) struct Provenance {
    pub model: String,
    pub quant: String,
    pub spec: bool,
    pub linear_drafter: Option<&'static str>,
    solospec_loaded: bool,
    solospec: Option<SoloSpecStats>,
    pub version: String,
    pub date: String,
    pub max_ctx: Option<usize>,
}

impl Provenance {
    pub(crate) fn new(
        model: String,
        quant: String,
        spec: bool,
        max_ctx: Option<usize>,
    ) -> Self {
        Self {
            model,
            quant,
            spec,
            linear_drafter: None,
            solospec_loaded: false,
            solospec: None,
            version: env!("CARGO_PKG_VERSION").to_owned(),
            date: utc_date(),
            max_ctx,
        }
    }

    fn record_solospec<'a>(&mut self, runs: impl Iterator<Item = &'a IterStat>) {
        self.solospec = runs
            .filter_map(|run| run.solospec)
            .reduce(SoloSpecStats::combine);
        if let Some(counts) = self.solospec {
            self.solospec_loaded = true;
            self.spec = counts.trees > 0;
        }
    }

    fn spec_label(&self) -> String {
        if self.solospec_loaded {
            "SoloSpec loaded".into()
        } else if self.spec {
            format!("{} / spec on", self.linear_drafter.unwrap_or("DFlash2"))
        } else {
            "spec off".into()
        }
    }

    fn as_json(&self) -> Value {
        let mut report = json!({
            "model": self.model,
            "quant": self.quant,
            "spec": self.spec,
            "bare_version": self.version,
            "date": self.date,
            "max_ctx": self.max_ctx,
        });
        if self.solospec_loaded {
            report["drafter"] = json!("solospec");
        } else if let Some(name) = self.linear_drafter {
            report["drafter"] = json!(name.to_ascii_lowercase());
        }
        if let Some(counts) = self.solospec {
            report["solospec"] = json!(counts);
        }
        report
    }
}

/// A single aggregated row of the `--ctx` sweep. `skipped_reason` is always present in JSON
/// (as `null` when the row ran) so charting tools can rely on a stable schema.
#[derive(Clone, Debug)]
pub(crate) struct CtxRow {
    pub target_ctx: usize,
    pub ctx_start: usize,
    pub ctx_end: usize,
    pub cached_tokens: usize,
    pub prefill_tok_s: f64,
    pub ttft_ms: f64,
    pub decode_tok_s: f64,
    pub accept_rate_pct: f64,
    pub mean_k: f64,
    /// Median NVML GPU energy integrated over decode, in Joules (`None` on old servers).
    pub decode_gpu_joules: Option<f64>,
    /// Median time-averaged NVML GPU power over decode, in Watts.
    pub decode_gpu_watts: Option<f64>,
    /// Median decoded tokens per GPU Joule.
    pub gpu_tok_per_j: Option<f64>,
    pub iters: usize,
    pub skipped_reason: Option<String>,
    pub samples: Vec<IterStat>,
}

impl CtxRow {
    fn skipped(target_ctx: usize, reason: String) -> Self {
        Self {
            target_ctx,
            ctx_start: 0,
            ctx_end: 0,
            cached_tokens: 0,
            prefill_tok_s: 0.0,
            ttft_ms: 0.0,
            decode_tok_s: 0.0,
            accept_rate_pct: 0.0,
            mean_k: 0.0,
            decode_gpu_joules: None,
            decode_gpu_watts: None,
            gpu_tok_per_j: None,
            iters: 0,
            skipped_reason: Some(reason),
            samples: Vec::new(),
        }
    }

    fn as_json(&self) -> Value {
        let samples: Vec<Value> = self.samples.iter().map(iter_json).collect();
        json!({
            "target_ctx": self.target_ctx,
            "ctx_start": self.ctx_start,
            "ctx_end": self.ctx_end,
            "cached_tokens": self.cached_tokens,
            "prefill_tok_s": self.prefill_tok_s,
            "ttft_ms": self.ttft_ms,
            "decode_tok_s": self.decode_tok_s,
            "accept_rate_pct": self.accept_rate_pct,
            "mean_k": self.mean_k,
            "decode_gpu_joules": self.decode_gpu_joules,
            "decode_gpu_watts": self.decode_gpu_watts,
            "gpu_tok_per_j": self.gpu_tok_per_j,
            "iters": self.iters,
            "skipped_reason": self.skipped_reason,
            "samples": samples,
        })
    }
}

#[derive(Clone, Debug)]
pub(crate) struct SweepReport {
    pub iters: usize,
    pub decode_tokens: usize,
    pub rows: Vec<CtxRow>,
}

#[derive(Clone, Debug)]
pub(crate) struct IterStat {
    pub solospec: Option<SoloSpecStats>,
    pub prompt_tokens: usize,
    pub cached_tokens: usize,
    pub output_tokens: usize,
    pub decode_tok_s: f64,
    pub ttft_ms: f64,
    pub took_ms: f64,
    pub prefill_tok_s: f64,
    pub accept_rate_pct: f64,
    pub mean_k: f64,
    /// NVML GPU energy integrated over `[t_first_token, t_finish]`, in Joules.
    pub decode_gpu_joules: Option<f64>,
    /// Time-averaged NVML GPU power over the decode interval, in Watts.
    pub decode_gpu_watts: Option<f64>,
    /// Decoded tokens per integrated GPU Joule.
    pub gpu_tok_per_j: Option<f64>,
    /// Server-reported integration method (e.g. `nvml_integrated`), when provided.
    pub gpu_energy_method: Option<String>,
}

struct SuiteSummary {
    prefill: WorkloadAvg,
    code: WorkloadAvg,
    prose: WorkloadAvg,
    iters: usize,
}

#[derive(Clone, Debug)]
struct WorkloadAvg {
    solospec: Option<SoloSpecStats>,
    label: &'static str,
    is_prefill_only: bool,
    prompt_tokens: usize,
    cached_tokens: usize,
    output_tokens: usize,
    decode_tok_s: f64,
    decode_best: f64,
    prefill_tok_s: f64,
    ttft_ms: f64,
    took_ms: f64,
    accept_rate_pct: f64,
    mean_k: f64,
    decode_gpu_joules: Option<f64>,
    decode_gpu_watts: Option<f64>,
    gpu_tok_per_j: Option<f64>,
    gpu_energy_method: Option<String>,
}

struct MemoryStats {
    used_bytes: u64,
    total_bytes: u64,
    available_bytes: u64,
}

pub(crate) struct BenchView {
    model_id: String,
    mode_summary: String,
    iterations: Vec<IterStat>,
    suite: Option<SuiteSummary>,
    sweep: Option<SweepReport>,
    provenance: Provenance,
    memory: Option<MemoryStats>,
    rss_mib: Option<u64>,
    gpu_power_mw: Option<u32>,
    /// `Some` selects the local prompt caption (`cold load`).
    cold_load_ms: Option<f64>,
    output_hash: Option<String>,
    emit_json: bool,
    json: Value,
}

#[derive(Default)]
struct Observation {
    solospec: Option<SoloSpecStats>,
    prompt_tokens: usize,
    cached_tokens: usize,
    completion_tokens: usize,
    server_ttft_ms: Option<f64>,
    server_decode_tok_s: Option<f64>,
    accept_rate_pct: Option<f64>,
    mean_k: Option<f64>,
    decode_gpu_joules: Option<f64>,
    decode_gpu_watts: Option<f64>,
    gpu_tok_per_j: Option<f64>,
    gpu_energy_method: Option<String>,
    first_token_ms: Option<f64>,
    last_token_ms: Option<f64>,
    took_ms: f64,
}

pub(crate) fn path_label(dir: &Path) -> String {
    dir.file_name()
        .map(|name| name.to_string_lossy().into_owned())
        .filter(|name| !name.is_empty())
        .unwrap_or_else(|| dir.display().to_string())
}

pub(crate) fn join_mode(head: &str, tags: &[&str], warmup: usize, iters: usize) -> String {
    let n = iters.max(1);
    let mut parts = Vec::with_capacity(tags.len() + 3);
    parts.push(head.to_owned());
    for tag in tags {
        parts.push((*tag).to_owned());
    }
    parts.push(format!("warmup {warmup}"));
    parts.push(if n == 1 {
        "1 iter".to_owned()
    } else {
        format!("{n} iters")
    });
    parts.join(" · ")
}

pub(crate) fn color_enabled(no_color: bool) -> bool {
    !no_color && io::stdout().is_terminal() && std::env::var_os("NO_COLOR").is_none()
}

pub(crate) fn terminal_cols() -> usize {
    if io::stdout().is_terminal() {
        crossterm::terminal::size()
            .map(|(width, _)| width as usize)
            .unwrap_or(92)
            .max(20)
    } else {
        92
    }
}

pub(crate) struct LocalReport {
    pub model_id: String,
    pub mode_summary: String,
    pub iterations: Vec<IterStat>,
    pub cold_load_ms: f64,
    pub output_hash: Option<String>,
    pub provenance: Provenance,
    pub json: Value,
    pub presentation: Presentation,
}

pub(crate) fn render_local(report: LocalReport) -> String {
    let color = color_enabled(report.presentation.no_color);
    format_report(&local_view(report), color, terminal_cols())
}

pub(crate) fn render_local_file(report: LocalReport, path: &str) -> Result<String, String> {
    let color = color_enabled(report.presentation.no_color);
    let mut view = local_view(report);
    write_json_file(path, &view.json)?;
    view.emit_json = false;
    Ok(format_report(&view, color, terminal_cols()))
}

fn local_view(report: LocalReport) -> BenchView {
    let integrated = runs_have_integrated(&report.iterations);
    let snapshot_mw = sample_gpu_power_mw();
    let mut json = report.json;
    merge_json(&mut json, energy_provenance(integrated, snapshot_mw.is_some()));
    BenchView {
        model_id: clean(&report.model_id),
        mode_summary: report.mode_summary,
        iterations: report.iterations,
        suite: None,
        sweep: None,
        provenance: report.provenance,
        memory: host_memory(),
        rss_mib: rss_mib(),
        gpu_power_mw: snapshot_mw,
        cold_load_ms: Some(report.cold_load_ms),
        output_hash: report.output_hash,
        emit_json: report.presentation.json,
        json,
    }
}

fn next_nonce() -> String {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos() as u64)
        .unwrap_or(0);
    let seq = BENCH_NONCE_SEQ.fetch_add(1, Ordering::Relaxed);
    format!("{nanos:x}-{seq}")
}

/// Deterministic ~2,048-token uncached technical Rust context prefixed with a unique nonce
/// so `bare serve` L1 / `.bssd` prefix caches never short-circuit cold prefill measurement.
fn build_prefill_2k_prompt(nonce: &str) -> String {
    let mut out = String::with_capacity(9600);
    out.push_str(&format!("// Benchmark session {nonce}\n"));
    let mut state = 0x9e37_79b9_7f4a_7c15_u64 ^ nonce.bytes().fold(0_u64, |acc, b| {
        acc.wrapping_mul(0x100_0000_01b3) ^ u64::from(b)
    });
    for i in 0..PREFILL_2K_BLOCKS {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let digest = state & 0xffff_ffff_ffff;
        out.push_str(&format!(
            "// Module stage_{i:04} (digest 0x{digest:012x})\n\
             pub fn transform_{i:04}(x: u64, k: u32) -> u64 {{ \
             x.rotate_left(k & 63).wrapping_mul(0x9E37_79B9_7F4A_7C15).wrapping_add({}) }}\n",
            i * 17 + 3
        ));
    }
    out.push_str("\nReply with the single word OK.");
    out
}

fn uncached_prompt(base: &str) -> String {
    format!("[bench-{}]\n{base}", next_nonce())
}

/// Parse a comma-separated `--ctx` list. `k`/`K` means 1024; plain integers are token counts.
pub(crate) fn parse_ctx_sizes(input: &str) -> Result<Vec<usize>, String> {
    let mut sizes = Vec::new();
    for raw in input.split(',') {
        let item = raw.trim();
        if item.is_empty() {
            return Err(format!("invalid --ctx list {input:?}: empty context size"));
        }
        let (digits, multiplier) = match item.strip_suffix(['k', 'K']) {
            Some(rest) => (rest, 1024_usize),
            None => (item, 1_usize),
        };
        if digits.is_empty() || !digits.bytes().all(|byte| byte.is_ascii_digit()) {
            return Err(format!(
                "invalid --ctx item {item:?}: use sizes like 2k, 8k, 32k or exact integers"
            ));
        }
        let value: usize = digits
            .parse()
            .map_err(|_| format!("invalid --ctx item {item:?}: size is too large"))?;
        let value = value
            .checked_mul(multiplier)
            .filter(|value| *value > 0)
            .ok_or_else(|| format!("invalid --ctx item {item:?}: size must be positive"))?;
        if !sizes.contains(&value) {
            sizes.push(value);
        }
    }
    if sizes.is_empty() {
        return Err("invalid --ctx list: no context sizes".to_owned());
    }
    Ok(sizes)
}

fn group_count(value: usize) -> String {
    let text = value.to_string();
    let mut out = String::with_capacity(text.len() + text.len() / 3);
    for (index, ch) in text.chars().enumerate() {
        if index > 0 && (text.len() - index).is_multiple_of(3) {
            out.push(',');
        }
        out.push(ch);
    }
    out
}

fn median_f64(values: &[f64]) -> f64 {
    if values.is_empty() {
        return 0.0;
    }
    let mut sorted = values.to_vec();
    sorted.sort_by(f64::total_cmp);
    let mid = sorted.len() / 2;
    if sorted.len() % 2 == 1 {
        sorted[mid]
    } else {
        (sorted[mid - 1] + sorted[mid]) / 2.0
    }
}

fn median_usize(values: &[usize]) -> usize {
    if values.is_empty() {
        return 0;
    }
    let mut sorted = values.to_vec();
    sorted.sort_unstable();
    let mid = sorted.len() / 2;
    if sorted.len() % 2 == 1 {
        sorted[mid]
    } else {
        (sorted[mid - 1] + sorted[mid]) / 2
    }
}

/// UTC calendar date (`YYYY-MM-DD`) derived from the system clock, no external crate needed.
pub(super) fn utc_date() -> String {
    let seconds = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs() as i64;
    let days = seconds.div_euclid(86_400);
    // Howard Hinnant's civil_from_days algorithm.
    let z = days + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let mut year = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = doy - (153 * mp + 2) / 5 + 1;
    let month = mp + if mp < 10 { 3 } else { -9 };
    if month <= 2 {
        year += 1;
    }
    format!("{year:04}-{month:02}-{day:02}")
}

fn progress(message: &str) {
    if io::stderr().is_terminal() || std::env::var_os("BARE_BENCH_PROGRESS").is_some() {
        eprintln!("bare bench: {message}");
    }
}

fn is_context_length_error(error: &str) -> bool {
    let text = error.to_ascii_lowercase();
    if text.contains("prompt length ") && text.contains(" outside 1..=") {
        return true;
    }
    [
        "context length",
        "context window",
        "max_seq_len",
        "max context",
        "maximum context",
        "sequence length",
        "too long",
    ]
    .iter()
    .any(|needle| text.contains(needle))
}

fn count_tokens(connection: &HttpConnection, model: &str, prompt: &str) -> Result<usize, String> {
    let request = json!({
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
    });
    let mut body = connection.post("/v1/messages/count_tokens", &request)?;
    let mut text = String::new();
    body.read_to_string(&mut text).map_err(|e| e.to_string())?;
    let value: Value = serde_json::from_str(&text)
        .map_err(|error| format!("invalid count_tokens response: {error}"))?;
    value["input_tokens"]
        .as_u64()
        .map(|count| count as usize)
        .ok_or_else(|| "count_tokens response is missing input_tokens".to_owned())
}

fn workload_json(workload: &WorkloadAvg) -> Value {
    json!({
        "solospec": workload.solospec,
        "label": workload.label,
        "is_prefill_only": workload.is_prefill_only,
        "ctx_start": workload.prompt_tokens,
        "ctx_end": workload.prompt_tokens + workload.output_tokens,
        "prompt_tokens": workload.prompt_tokens,
        "completion_tokens": workload.output_tokens,
        "cached_tokens": workload.cached_tokens,
        "prefill_tok_s": workload.prefill_tok_s,
        "ttft_ms": workload.ttft_ms,
        "decode_tok_s": workload.decode_tok_s,
        "accept_rate_pct": workload.accept_rate_pct,
        "mean_k": workload.mean_k,
        "decode_gpu_joules": workload.decode_gpu_joules,
        "decode_gpu_watts": workload.decode_gpu_watts,
        "gpu_tok_per_j": workload.gpu_tok_per_j,
        "gpu_energy_method": workload.gpu_energy_method,
    })
}

fn merge_json(target: &mut Value, extra: Value) {
    if let (Value::Object(map), Value::Object(other)) = (target, extra) {
        for (key, value) in other {
            map.insert(key, value);
        }
    }
}

fn iter_json(sample: &IterStat) -> Value {
    json!({
        "solospec": sample.solospec,
        "prompt_tokens": sample.prompt_tokens,
        "cached_tokens": sample.cached_tokens,
        "completion_tokens": sample.output_tokens,
        "ctx_start": sample.prompt_tokens,
        "ctx_end": sample.prompt_tokens + sample.output_tokens,
        "prefill_tok_s": sample.prefill_tok_s,
        "ttft_ms": sample.ttft_ms,
        "decode_tok_s": sample.decode_tok_s,
        "accept_rate_pct": sample.accept_rate_pct,
        "mean_k": sample.mean_k,
        "took_ms": sample.took_ms,
        "decode_gpu_joules": sample.decode_gpu_joules,
        "decode_gpu_watts": sample.decode_gpu_watts,
        "gpu_tok_per_j": sample.gpu_tok_per_j,
        "gpu_energy_method": sample.gpu_energy_method,
    })
}

/// Varied deterministic synthetic Rust + systems prose. BPE compresses it naturally and
/// DFlash2 sees realistic drafting material, unlike repeated filler strings.
fn ctx_corpus(seed: u64) -> String {
    const PROSE: &[&str] = &[
        "A paged KV cache allocates fixed-size blocks on demand so a long request never reserves memory for tokens it may never generate.",
        "Unified CPU-GPU memory lets the scheduler stage cold expert weights from NVMe while the target model keeps its hot path resident.",
        "Speculative decoding proposes several draft tokens per target step; acceptance decides how many of them survive verification.",
        "The ring buffer tracks outstanding lanes without locking the hot path, which keeps tail latency stable under mixed short and long requests.",
        "Byte-level tokenizers preserve whitespace and punctuation exactly, so synthetic code compresses the way real repository snapshots do.",
        "Prefix caching hashes whole blocks; changing a single leading byte invalidates every downstream block in both RAM and the SSD tier.",
        "FP4 expert weights paired with FP8 dense projections trade a small accuracy budget for a substantial reduction in memory bandwidth.",
        "The prefill chunk size bounds the largest attention kernel, trading extra launch overhead against peak working-set pressure.",
    ];
    let mut out = String::with_capacity(700_000);
    let mut state = seed ^ 0x9e37_79b9_7f4a_7c15;
    let mut index = 0_usize;
    while out.len() < 650_000 {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        let pick = (state >> 33) as usize;
        match pick % 3 {
            0 => out.push_str(&format!(
                "// stage_{index:05} digest 0x{:012x} ring_slot {}\n",
                pick & 0xffff_ffff_ffff,
                pick % 97
            )),
            1 => out.push_str(&format!(
                "pub fn transform_{index:05}(x: u64, k: u32) -> u64 {{ x.rotate_left(k & 63).wrapping_mul(0x9E37_79B9_7F4A_7C15).wrapping_add({}) }}\n",
                index * 17 + 3
            )),
            _ => {
                out.push_str(PROSE[(pick >> 6) % PROSE.len()]);
                out.push('\n');
            }
        }
        index += 1;
    }
    out
}

fn build_ctx_prompt(nonce: &str, body: &str, decode_tokens: usize) -> String {
    format!(
        "// bench-{nonce}\n{body}\n\n\
         TASK: Using the material above, write a detailed implementation note. \
         Continue writing until you have produced exactly {decode_tokens} tokens. \
         Do not stop early, do not ask questions, and do not summarise; output only the note."
    )
}

/// Calibrates the chat-template framing difference between `/v1/messages/count_tokens` and
/// the `usage.prompt_tokens` actually reported by `/v1/chat/completions`, then binary-searches
/// a unique prompt to the exact requested wire token count.
struct CtxCalibrator {
    available: bool,
    overhead: i64,
}

impl CtxCalibrator {
    fn new(connection: &HttpConnection, model: &str, effort: Option<&str>) -> Self {
        let probe = uncached_prompt("Reply with the single word OK.");
        let counted = count_tokens(connection, model, &probe);
        let actual = chat_once(connection, model, &probe, 1, effort).map(|stat| stat.prompt_tokens);
        match (counted, actual) {
            (Ok(count), Ok(prompt_tokens)) => Self {
                available: true,
                overhead: prompt_tokens as i64 - count as i64,
            },
            _ => Self {
                available: false,
                overhead: 0,
            },
        }
    }

    fn desired(&self, target: usize) -> usize {
        (target as i64 - self.overhead).clamp(1, i64::MAX) as usize
    }

    fn calibrate(
        &self,
        connection: &HttpConnection,
        model: &str,
        target: usize,
        decode_tokens: usize,
        nonce: &str,
        corpus: &str,
    ) -> String {
        // Character boundaries let us trim to a single byte without splitting a UTF-8 codepoint.
        let mut boundaries: Vec<usize> = corpus.char_indices().map(|(index, _)| index).collect();
        boundaries.push(corpus.len());
        let desired = self.desired(target);
        let count_at = |index: usize| -> usize {
            let prompt = build_ctx_prompt(nonce, &corpus[..boundaries[index]], decode_tokens);
            count_tokens(connection, model, &prompt).unwrap_or(usize::MAX)
        };
        if !self.available {
            let estimate = desired.saturating_mul(3).clamp(64, boundaries.len() - 1);
            return build_ctx_prompt(nonce, &corpus[..boundaries[estimate]], decode_tokens);
        }
        let mut low = 0_usize;
        let mut high = boundaries.len() - 1;
        let mut best_index = 0_usize;
        let mut best_count = count_at(0);
        while low <= high {
            let middle = low + (high - low) / 2;
            let count = count_at(middle);
            if count <= desired {
                best_index = middle;
                best_count = count;
                low = middle + 1;
            } else if middle == 0 {
                break;
            } else {
                high = middle - 1;
            }
        }
        // One character at a time lands on the exact token count (or the closest achievable).
        for _ in 0..16 {
            if best_count == desired {
                break;
            }
            if best_count < desired {
                if best_index + 1 >= boundaries.len() {
                    break;
                }
                let count = count_at(best_index + 1);
                if count > desired {
                    break;
                }
                best_index += 1;
                best_count = count;
            } else if best_index == 0 {
                break;
            } else {
                let count = count_at(best_index - 1);
                if count < desired {
                    break;
                }
                best_index -= 1;
                best_count = count;
            }
        }
        build_ctx_prompt(nonce, &corpus[..boundaries[best_index]], decode_tokens)
    }
}

struct ServerMeta {
    max_ctx: Option<usize>,
    quant: String,
    spec_hint: bool,
    solospec_loaded: bool,
}

fn quant_from_config(config: &Value) -> String {
    let Some(quant) = config.get("quantization_config").filter(|v| v.is_object()) else {
        return "unknown".to_owned();
    };
    let algorithm = quant["quant_algo"].as_str().unwrap_or_default();
    if config["model_type"] == "qwen4_moe" && algorithm == "MIXED_PRECISION" {
        if let Some(layers) = quant["quantized_layers"].as_object() {
            let has = |algo: &str| layers.values().any(|q| q["quant_algo"] == algo);
            if has("NVFP4") && has("FP8_PER_CHANNEL_PER_TOKEN") {
                return "NVFP4 + FP8 + BF16".into();
            }
        }
    }
    let method = quant["quant_method"].as_str().unwrap_or_default();
    let quant_type = quant["quant_type"].as_str().unwrap_or_default();
    let bits = quant["config_groups"]["group_0"]["weights"]["num_bits"]
        .as_u64()
        .unwrap_or(0);
    let weight_type = quant["config_groups"]["group_0"]["weights"]["type"]
        .as_str()
        .unwrap_or_default();
    let label = format!("{algorithm} {method} {quant_type}").to_ascii_uppercase();
    if label.contains("NVFP4")
        || (method.eq_ignore_ascii_case("modelopt")
            && bits == 4
            && weight_type.eq_ignore_ascii_case("float"))
    {
        "NVFP4".to_owned()
    } else if label.contains("FP8") {
        "FP8".to_owned()
    } else if label.contains("INT8") {
        "INT8".to_owned()
    } else if label.contains("INT4") {
        "INT4".to_owned()
    } else if method.is_empty() {
        "unknown".to_owned()
    } else {
        method.to_ascii_uppercase()
    }
}

fn config_max_ctx(config: &Value) -> Option<usize> {
    config["max_seq_len"]
        .as_u64()
        .or_else(|| config["max_position_embeddings"].as_u64())
        .or_else(|| config["text_config"]["max_position_embeddings"].as_u64())
        .and_then(|value| (value > 0).then_some(value as usize))
}

/// Detects the context limit and quantization from server telemetry and from a local
/// `config.json` reachable through the `/v1/models` `root` / `parent` / `id` fields.
fn discover_server_meta(
    connection: &HttpConnection,
    models: &Value,
    model: &str,
    explicit_max: Option<usize>,
) -> ServerMeta {
    let telemetry = connection.get_json(MONITOR_PATH).ok();
    let mut max_ctx = explicit_max.filter(|value| *value > 0);
    let mut quant = String::new();
    let mut spec_hint = false;
    if let Some(shot) = &telemetry {
        if max_ctx.is_none() {
            for key in [
                "max_seq_len",
                "max_ctx",
                "max_context_length",
                "max_position_embeddings",
            ] {
                if let Some(value) = shot[key].as_u64().filter(|value| *value > 0) {
                    max_ctx = Some(value as usize);
                    break;
                }
            }
        }
        quant = shot["quant"]
            .as_str()
            .or_else(|| shot["quantization"].as_str())
            .unwrap_or_default()
            .to_ascii_uppercase();
        spec_hint = shot["spec"].as_bool().unwrap_or(false)
            || shot["dflash2"].as_bool().unwrap_or(false)
            || shot["drafter"]
                .as_str()
                .is_some_and(|name| name.to_ascii_lowercase().contains("dflash"));
    }
    let entry = models["data"]
        .as_array()
        .and_then(|items| items.iter().find(|item| item["id"].as_str() == Some(model)));
    let mut candidates = Vec::new();
    for key in ["root", "parent", "id"] {
        if let Some(value) = entry.and_then(|item| item[key].as_str()) {
            candidates.push(value.to_owned());
        }
    }
    candidates.push(model.to_owned());
    for candidate in candidates {
        let path = Path::new(&candidate);
        let config_path = if path.join("config.json").is_file() {
            path.join("config.json")
        } else if candidate.ends_with("config.json") && path.is_file() {
            path.to_path_buf()
        } else {
            continue;
        };
        let Ok(text) = std::fs::read_to_string(&config_path) else {
            continue;
        };
        let Ok(config) = serde_json::from_str::<Value>(&text) else {
            continue;
        };
        if max_ctx.is_none() {
            max_ctx = config_max_ctx(&config);
        }
        if quant.is_empty() || quant == "UNKNOWN" {
            quant = quant_from_config(&config);
        }
        break;
    }
    ServerMeta {
        max_ctx,
        quant: if quant.is_empty() {
            "unknown".to_owned()
        } else {
            quant
        },
        spec_hint,
        solospec_loaded: telemetry.is_some_and(|s| s["solospec_loaded"] == true),
    }
}

fn write_json_file(path: &str, json: &Value) -> Result<(), String> {
    let text = serde_json::to_string_pretty(json)
        .map_err(|error| format!("could not serialize bench JSON: {error}"))?;
    std::fs::write(path, format!("{text}\n"))
        .map_err(|error| format!("could not write bench JSON to {path}: {error}"))
}

/// Provenance for a local standalone-engine benchmark, read from `<model_dir>/config.json`.
pub(crate) fn local_provenance(dir: &Path, spec: bool) -> Provenance {
    let mut quant = "unknown".to_owned();
    let mut max_ctx = None;
    if let Ok(text) = std::fs::read_to_string(dir.join("config.json")) {
        if let Ok(config) = serde_json::from_str::<Value>(&text) {
            quant = quant_from_config(&config);
            max_ctx = config_max_ctx(&config);
        }
    }
    Provenance::new(path_label(dir), quant, spec, max_ctx)
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct HttpTarget {
    pub url: String,
    pub model: Option<String>,
    pub label: Option<String>,
}

/// Resolves which HTTP endpoint(s) `bare bench` should measure.
/// Explicit `--url` / `BARE_CHAT_URL` always targets only that endpoint;
/// otherwise discovers all running local BARE servers on ports `8080..=8089`.
pub(crate) fn resolve_http_targets(
    explicit_url: Option<String>,
    api_key: Option<&str>,
    requested_model: Option<String>,
) -> Result<Vec<HttpTarget>, String> {
    if let Some(url) = explicit_url {
        return Ok(vec![HttpTarget {
            url,
            model: requested_model,
            label: None,
        }]);
    }
    let discovered = monitor_cli::discover_local_servers(api_key, PROBE_TIMEOUT);
    resolve_http_targets_from(&discovered, api_key, requested_model)
}

fn resolve_http_targets_from(
    discovered: &[MonitorTarget],
    api_key: Option<&str>,
    requested_model: Option<String>,
) -> Result<Vec<HttpTarget>, String> {
    if discovered.is_empty() {
        return Ok(vec![HttpTarget {
            url: DEFAULT_URL.to_owned(),
            model: requested_model,
            label: None,
        }]);
    }
    let Some(query) = requested_model.filter(|q| !q.is_empty()) else {
        return Ok(discovered
            .iter()
            .map(|target| HttpTarget {
                url: target.url.clone(),
                model: None,
                label: Some(target.label()),
            })
            .collect());
    };
    let timeout = Duration::from_secs(2);
    let advertised: Vec<Vec<String>> = std::thread::scope(|scope| {
        let probes: Vec<_> = discovered
            .iter()
            .map(|target| {
                scope.spawn(move || {
                    let ids = HttpConnection::new(&target.url, api_key.map(str::to_owned), timeout, timeout)
                        .ok()
                        .and_then(|conn| conn.get_json("/v1/models").ok())
                        .map(|response| {
                            response["data"]
                                .as_array()
                                .into_iter()
                                .flatten()
                                .filter_map(|item| item["id"].as_str())
                                .filter(|id| !id.is_empty())
                                .map(str::to_owned)
                                .collect::<Vec<_>>()
                        })
                        .unwrap_or_default();
                    if ids.is_empty() {
                        target.model.clone().into_iter().collect()
                    } else {
                        ids
                    }
                })
            })
            .collect();
        probes
            .into_iter()
            .map(|probe| probe.join().unwrap_or_default())
            .collect()
    });
    let match_pass = |exact: bool| -> Vec<HttpTarget> {
        let q = query.to_ascii_lowercase();
        let mut seen = HashSet::new();
        let mut matches = Vec::new();
        for (target, ids) in discovered.iter().zip(&advertised) {
            let label = target.label();
            for (idx, model_id) in ids.iter().enumerate() {
                let short = display_model(model_id);
                let hit = if exact {
                    model_id.eq_ignore_ascii_case(&query)
                        || short.eq_ignore_ascii_case(&query)
                        || (idx == 0 && label.eq_ignore_ascii_case(&query))
                } else {
                    model_id.to_ascii_lowercase().contains(&q)
                        || short.to_ascii_lowercase().contains(&q)
                        || (idx == 0 && label.to_ascii_lowercase().contains(&q))
                };
                if hit && seen.insert((target.url.clone(), model_id.clone())) {
                    matches.push(HttpTarget {
                        url: target.url.clone(),
                        model: Some(model_id.clone()),
                        label: Some(label.clone()),
                    });
                }
            }
        }
        matches
    };
    let exact = match_pass(true);
    let matches = if exact.is_empty() {
        match_pass(false)
    } else {
        exact
    };
    if matches.is_empty() {
        let summary: Vec<String> = discovered
            .iter()
            .map(|target| format!("{} ({})", target.label(), target.url))
            .collect();
        return Err(format!(
            "no local bare server serves model {query:?}; running: {}",
            summary.join(", ")
        ));
    }
    Ok(matches)
}

fn benchmark_ctx_sweep_single(opts: &HttpBench) -> Result<BenchView, String> {
    let connection = HttpConnection::new(
        &opts.url,
        opts.api_key.clone(),
        Duration::from_secs(600),
        Duration::from_secs(30),
    )?;
    let endpoint = connection.endpoint_url();
    let (model, models) = discover_models(&connection, &endpoint, opts.model.clone())?;
    let meta = discover_server_meta(&connection, &models, &model, opts.max_ctx);
    progress(&format!(
        "starting context sweep · model {} · quant {} · iters {}",
        display_model(&model),
        meta.quant,
        opts.iters.max(1)
    ));
    let effort = opts.effort(&models);
    let calibrator = CtxCalibrator::new(&connection, &model, effort);
    let corpus = ctx_corpus(0x5eed_1234_5678_9abc);
    let iters = opts.iters.max(1);
    let mut rows = Vec::with_capacity(opts.ctx_sizes.len());
    let mut observed_spec = meta.spec_hint;
    for (index, &target) in opts.ctx_sizes.iter().enumerate() {
        progress(&format!(
            "size {}/{} · target {} tokens",
            index + 1,
            opts.ctx_sizes.len(),
            group_count(target)
        ));
        if let Some(max) = meta.max_ctx {
            if target > max || target.saturating_add(opts.tokens) > max {
                let reason = format!(
                    "skipped: {} + {} exceeds max context {}",
                    group_count(target),
                    group_count(opts.tokens),
                    group_count(max)
                );
                progress(&reason);
                rows.push(CtxRow::skipped(target, reason));
                continue;
            }
        }
        let mut samples = Vec::with_capacity(iters);
        let mut skip_reason = None;
        for iter in 0..iters {
            let nonce = next_nonce();
            progress(&format!(
                "size {} · iter {}/{} · calibrating exact prompt",
                group_count(target),
                iter + 1,
                iters
            ));
            let prompt = calibrator.calibrate(
                &connection,
                &model,
                target,
                opts.tokens,
                &nonce,
                &corpus,
            );
            progress(&format!(
                "size {} · iter {}/{} · prefill + decode",
                group_count(target),
                iter + 1,
                iters
            ));
            match chat_once(&connection, &model, &prompt, opts.tokens, effort) {
                Ok(sample) => {
                    observed_spec |= sample.mean_k > 0.0 || sample.accept_rate_pct > 0.0;
                    samples.push(sample);
                }
                Err(error) if is_context_length_error(&error) => {
                    skip_reason = Some(format!("skipped: {error}"));
                    break;
                }
                Err(error) => return Err(error),
            }
        }
        if let Some(reason) = skip_reason {
            rows.push(CtxRow::skipped(target, reason));
            continue;
        }
        let prompts: Vec<usize> = samples.iter().map(|s| s.prompt_tokens).collect();
        let ends: Vec<usize> = samples
            .iter()
            .map(|s| s.prompt_tokens + s.output_tokens)
            .collect();
        let field = |pick: fn(&IterStat) -> f64| median_f64(&samples.iter().map(pick).collect::<Vec<_>>());
        let energy_field = |pick: fn(&IterStat) -> Option<f64>| {
            let values: Vec<f64> = samples.iter().filter_map(pick).collect();
            (!values.is_empty()).then(|| median_f64(&values))
        };
        rows.push(CtxRow {
            target_ctx: target,
            ctx_start: median_usize(&prompts),
            ctx_end: median_usize(&ends),
            cached_tokens: median_usize(
                &samples.iter().map(|s| s.cached_tokens).collect::<Vec<_>>(),
            ),
            prefill_tok_s: field(|s| s.prefill_tok_s),
            ttft_ms: field(|s| s.ttft_ms),
            decode_tok_s: field(|s| s.decode_tok_s),
            accept_rate_pct: field(|s| s.accept_rate_pct),
            mean_k: field(|s| s.mean_k),
            decode_gpu_joules: energy_field(|s| s.decode_gpu_joules),
            decode_gpu_watts: energy_field(|s| s.decode_gpu_watts),
            gpu_tok_per_j: energy_field(|s| s.gpu_tok_per_j),
            iters: samples.len(),
            skipped_reason: None,
            samples,
        });
    }
    let mut provenance = Provenance::new(
        display_model(&model).to_owned(),
        meta.quant,
        observed_spec,
        meta.max_ctx,
    );
    provenance.solospec_loaded = meta.solospec_loaded;
    provenance.record_solospec(rows.iter().flat_map(|row| &row.samples));
    let json = sweep_json(&endpoint, opts, &provenance, &rows);
    Ok(BenchView {
        model_id: clean(display_model(&model)),
        mode_summary: format!(
            "{endpoint} · ctx sweep · {} · {} tok decode · median of {} {}",
            opts.ctx_sizes
                .iter()
                .map(|size| group_count(*size))
                .collect::<Vec<_>>()
                .join(","),
            group_count(opts.tokens),
            iters,
            if iters == 1 { "iter" } else { "iters" }
        ),
        iterations: Vec::new(),
        suite: None,
        sweep: Some(SweepReport {
            iters,
            decode_tokens: opts.tokens,
            rows,
        }),
        provenance,
        memory: connection
            .get_json(MONITOR_PATH)
            .ok()
            .and_then(|value| serde_json::from_value::<MonitorSnapshot>(value).ok())
            .as_ref()
            .and_then(memory_from_snapshot),
        rss_mib: None,
        gpu_power_mw: None,
        cold_load_ms: None,
        output_hash: None,
        emit_json: opts.json && opts.json_out.is_none(),
        json,
    })
}

/// Self-describing NVML provenance shared by every JSON report. `integrated` means the
/// server supplied time-integrated `usage` energy; `snapshot` means only a 1 Hz
/// `/telemetry/v1` power sample was available.
fn energy_provenance(integrated: bool, snapshot: bool) -> Value {
    let has_nvml = integrated || snapshot;
    let source: Value = if has_nvml { json!("NVML") } else { Value::Null };
    let method: Value = if integrated {
        json!("time_integrated")
    } else if snapshot {
        json!("snapshot")
    } else {
        Value::Null
    };
    json!({
        "gpu_power_source": source,
        "gpu_power_scope": "gpu_only",
        "gpu_energy_method": method,
    })
}

fn runs_have_integrated(runs: &[IterStat]) -> bool {
    runs.iter().any(|sample| {
        sample.decode_gpu_joules.is_some()
            || sample.decode_gpu_watts.is_some()
            || sample.gpu_tok_per_j.is_some()
    })
}

fn sweep_json(endpoint: &str, opts: &HttpBench, provenance: &Provenance, rows: &[CtxRow]) -> Value {
    let integrated = rows.iter().any(|row| {
        row.decode_gpu_joules.is_some()
            || row.decode_gpu_watts.is_some()
            || row.gpu_tok_per_j.is_some()
            || row.samples.iter().any(|sample| {
                sample.decode_gpu_joules.is_some()
                    || sample.decode_gpu_watts.is_some()
                    || sample.gpu_tok_per_j.is_some()
            })
    });
    let mut report = provenance.as_json();
    if let Value::Object(map) = &mut report {
        map.insert("endpoint".to_owned(), json!(endpoint));
        map.insert("iters".to_owned(), json!(opts.iters.max(1)));
        map.insert("decode_tokens".to_owned(), json!(opts.tokens));
        map.insert(
            "target_ctx".to_owned(),
            json!(opts.ctx_sizes.iter().sum::<usize>()),
        );
        map.insert(
            "rows".to_owned(),
            json!(rows.iter().map(CtxRow::as_json).collect::<Vec<_>>()),
        );
    }
    merge_json(&mut report, energy_provenance(integrated, false));
    report
}

fn display_model(model: &str) -> &str {
    if model.contains('/') {
        Path::new(model)
            .file_name()
            .and_then(|name| name.to_str())
            .unwrap_or(model)
    } else {
        model
    }
}

fn benchmark_http_single(opts: &HttpBench) -> Result<BenchView, String> {
    let read_timeout = if opts.ctx_sizes.is_empty() {
        Duration::from_secs(300)
    } else {
        Duration::from_secs(600)
    };
    let connection = HttpConnection::new(
        &opts.url,
        opts.api_key.clone(),
        read_timeout,
        Duration::from_secs(30),
    )?;
    if !opts.ctx_sizes.is_empty() {
        return benchmark_ctx_sweep_single(opts);
    }
    let endpoint = connection.endpoint_url();
    let (model, models) = discover_models(&connection, &endpoint, opts.model.clone())?;
    let meta = discover_server_meta(&connection, &models, &model, opts.max_ctx);
    let mut provenance = Provenance::new(
        display_model(&model).to_owned(),
        meta.quant,
        meta.spec_hint,
        meta.max_ctx,
    );
    provenance.solospec_loaded = meta.solospec_loaded;
    let iters = opts.iters.max(1);
    let warmup_tokens = opts.tokens.min(16);
    let effort = opts.effort(&models);

    let view = if let Some(prompt) = &opts.prompt {
        for _ in 0..opts.warmup {
            let _ = chat_once(
                &connection,
                &model,
                prompt,
                warmup_tokens,
                effort,
            )?;
        }
        let mut samples = Vec::with_capacity(iters);
        for _ in 0..iters {
            samples.push(chat_once(
                &connection,
                &model,
                prompt,
                opts.tokens,
                effort,
            )?);
        }
        let snapshot = connection
            .get_json(MONITOR_PATH)
            .ok()
            .and_then(|value| serde_json::from_value::<MonitorSnapshot>(value).ok());
        view_from_http(
            opts,
            &endpoint,
            &model,
            samples,
            snapshot.as_ref(),
            iters,
            provenance,
        )
    } else {
        for _ in 0..opts.warmup {
            let _ = chat_once(
                &connection,
                &model,
                &uncached_prompt(HTTP_CODE_PROMPT),
                warmup_tokens,
                effort,
            )?;
        }
        let mut prefill_runs = Vec::with_capacity(iters);
        let mut code_runs = Vec::with_capacity(iters);
        let mut prose_runs = Vec::with_capacity(iters);
        for _ in 0..iters {
            let prefill_prompt = build_prefill_2k_prompt(&next_nonce());
            prefill_runs.push(chat_once(
                &connection,
                &model,
                &prefill_prompt,
                1,
                effort,
            )?);
            code_runs.push(chat_once(
                &connection,
                &model,
                &uncached_prompt(HTTP_CODE_PROMPT),
                opts.tokens,
                effort,
            )?);
            prose_runs.push(chat_once(
                &connection,
                &model,
                &uncached_prompt(HTTP_PROSE_PROMPT),
                opts.tokens,
                effort,
            )?);
        }
        let snapshot = connection
            .get_json(MONITOR_PATH)
            .ok()
            .and_then(|value| serde_json::from_value::<MonitorSnapshot>(value).ok());
        view_from_http_suite(
            opts,
            &endpoint,
            &model,
            prefill_runs,
            code_runs,
            prose_runs,
            snapshot.as_ref(),
            iters,
            provenance,
        )
    };
    Ok(view)
}

pub(crate) fn benchmark_http(opts: &HttpBench) -> Result<BenchView, String> {
    let view = benchmark_http_single(opts)?;
    if let Some(path) = &opts.json_out {
        write_json_file(path, &view.json)?;
        progress(&format!("wrote JSON report to {path}"));
    }
    Ok(view)
}

/// Benchmarks one or more HTTP servers sequentially so co-hosted models never
/// contend on GPU memory bandwidth.
pub(crate) fn benchmark_http_targets(
    opts: &HttpBench,
    targets: &[HttpTarget],
) -> Result<Vec<BenchView>, String> {
    if targets.is_empty() {
        return Ok(vec![benchmark_http(opts)?]);
    }
    if targets.len() == 1 {
        let mut single = opts.clone();
        single.url = targets[0].url.clone();
        single.model = targets[0].model.clone();
        return Ok(vec![benchmark_http(&single)?]);
    }
    progress(&format!(
        "benchmarking {} local servers sequentially",
        targets.len()
    ));
    let mut views = Vec::with_capacity(targets.len());
    for (idx, target) in targets.iter().enumerate() {
        let name = target.label.as_deref().unwrap_or(&target.url);
        progress(&format!(
            "server {}/{}: {} ({})",
            idx + 1,
            targets.len(),
            name,
            target.url
        ));
        let mut per_target = opts.clone();
        per_target.url = target.url.clone();
        per_target.model = target.model.clone();
        let view = benchmark_http_single(&per_target)
            .map_err(|err| format!("{name} ({}): {err}", target.url))?;
        views.push(view);
    }
    if let Some(path) = &opts.json_out {
        let combined = json!({
            "bare_version": env!("CARGO_PKG_VERSION"),
            "date": utc_date(),
            "servers": views.iter().map(|v| v.json.clone()).collect::<Vec<_>>(),
        });
        write_json_file(path, &combined)?;
        progress(&format!("wrote JSON report to {path}"));
    }
    Ok(views)
}

pub(crate) fn format_reports(views: &[BenchView], color: bool, width: usize) -> String {
    if views.len() == 1 {
        return format_report(&views[0], color, width);
    }
    let mut out = String::new();
    for view in views {
        out.push_str(&format_report(view, color, width));
    }
    out
}

/// The report in the active theme, or plain text without colour.
pub(crate) fn format_report(view: &BenchView, color: bool, width: usize) -> String {
    let ink = if color {
        Ink::new(theme::active(), true)
    } else {
        Ink::plain()
    };
    format_report_with(view, &ink, width)
}

const MARGIN: usize = 3;

fn format_report_with(view: &BenchView, ink: &Ink, width: usize) -> String {
    let width = width.clamp(60, 112);
    let end = width - MARGIN;
    let mut rows = header_rows(view, end);
    if let Some(counts) = view.provenance.solospec {
        let label = crate::qwen35_cli::solospec_label(counts);
        rows.push(Row::new().gap(MARGIN).text(theme::clip(&label, end - MARGIN), ACCENT));
        rows.push(Row::new());
    }
    if let Some(sweep) = &view.sweep {
        rows.extend(sweep_rows(sweep, width));
    } else if let Some(suite) = &view.suite {
        rows.extend(suite_rows(view, suite, width));
    } else {
        rows.extend(single_rows(view, width));
    }
    rows.push(Row::new());
    rows.push(rule(end));
    rows.push(
        Row::new()
            .gap(MARGIN)
            .text(format!("bare v{}", view.provenance.version), MUTED)
            .right(Row::new().text(view.provenance.date.clone(), MUTED), end),
    );
    let mut out = String::new();
    for row in &rows {
        out.push_str(&row.line(ink));
        out.push('\n');
    }
    if ink.color {
        // Hand the terminal back before anything else prints.
        out.insert_str(out.len() - 1, ink.reset());
    }
    if view.emit_json {
        out.push_str(&format!("BARE_BENCH_JSON {}\n", view.json));
    }
    out
}

fn rule(end: usize) -> Row {
    Row::new().gap(MARGIN).text("─".repeat(end - MARGIN), RULE)
}

/// Where the run went: `http://127.0.0.1:8080`, or `local engine`.
fn run_target(view: &BenchView) -> String {
    match view.mode_summary.split(" · ").next() {
        Some("local") | None => "local engine".to_owned(),
        Some(head) => head.to_owned(),
    }
}

/// `256 tokens   ·   0 warmups   ·   1 iteration` from the mode summary.
fn run_detail(view: &BenchView) -> String {
    let plural = |n: &str, one: &str, many: &str| {
        format!("{n} {}", if n == "1" { one } else { many })
    };
    view.mode_summary
        .split(" · ")
        .skip(1)
        .map(|part| {
            let words: Vec<&str> = part.split(' ').collect();
            match words.as_slice() {
                [n, "tok"] => plural(n, "token", "tokens"),
                ["warmup", n] => plural(n, "warmup", "warmups"),
                [n, "iter" | "iters"] => plural(n, "iteration", "iterations"),
                _ => part.to_owned(),
            }
        })
        .collect::<Vec<_>>()
        .join("   ·   ")
}

fn header_rows(view: &BenchView, end: usize) -> Vec<Row> {
    let status = Row::new().text("● COMPLETED", ACCENT_BOLD);
    let model_col = MARGIN + 18;
    let room = end.saturating_sub(model_col + status.width() + 2);
    let title = Row::new()
        .gap(MARGIN)
        .text("BARE", ACCENT_BOLD)
        .text(" / BENCH", MUTED.bold())
        .at(model_col)
        .text(theme::clip(display_model(&view.model_id), room), STRONG)
        .right(status, end);
    let provenance = &view.provenance;
    let mut config = vec![provenance.quant.clone(), provenance.spec_label()];
    if let Some(ctx) = provenance.max_ctx {
        config.push(format!("max ctx {}", group_count(ctx)));
    }
    let target = Row::new().text(run_target(view), MUTED);
    let room = end.saturating_sub(MARGIN + target.width() + 3);
    vec![
        Row::new(),
        title,
        rule(end),
        Row::new()
            .gap(MARGIN)
            .text(theme::clip(&config.join("   ·   "), room), MUTED)
            .right(target, end),
        Row::new(),
    ]
}

/// One decode row of the DECODE section.
struct DecodeLine {
    label: String,
    tok_s: f64,
    tok_step: f64,
    accept: f64,
}

/// `DECODE  Throughput ... TPOT  Tok/step  Acceptance`, one row per line,
/// each with a bar against the fastest.
fn decode_rows(lines: &[DecodeLine], width: usize) -> Vec<Row> {
    let end = width - MARGIN;
    let value_end = 24;
    let (bar, ends) = if width >= 96 {
        (Some((27, end - 79)), [end - 37, end - 19, end])
    } else {
        let step = (end - value_end) / 3;
        (None, [value_end + step, value_end + 2 * step, end])
    };
    let cell = |row: Row, text: String, tone: Tone, col_end: usize| {
        let w = theme::width(&text);
        row.at(col_end.saturating_sub(w)).text(text, tone)
    };
    let mut header = Row::new()
        .gap(MARGIN)
        .text("DECODE", MUTED)
        .at(14)
        .text("Throughput", MUTED);
    for (title, col_end) in ["TPOT", "Tok/step", "Acceptance"].into_iter().zip(ends) {
        header = cell(header, title.to_owned(), MUTED, col_end);
    }
    let mut rows = vec![header];
    let fastest = lines.iter().map(|l| l.tok_s).fold(0.0, f64::max);
    for line in lines {
        rows.push(Row::new());
        let mut row = Row::new().gap(MARGIN).text(line.label.clone(), STRONG);
        row = cell(row, format!("{:.1} tok/s", line.tok_s), ACCENT_BOLD, value_end);
        if let Some((start, cells)) = bar {
            let fraction = if fastest > 0.0 { line.tok_s / fastest } else { 0.0 };
            row = row.at(start).append(theme::meter(fraction, cells));
        }
        let tpot = if line.tok_s > 0.0 {
            format!("{:.1} ms", 1000.0 / line.tok_s)
        } else {
            "—".to_owned()
        };
        let tok_step = if line.tok_step > 0.0 { format!("{:.2}", line.tok_step) } else { "—".into() };
        let accept = if line.accept > 0.0 { format!("{:.1}%", line.accept) } else { "—".into() };
        for (text, col_end) in [tpot, tok_step, accept].into_iter().zip(ends) {
            row = cell(row, text, FG, col_end);
        }
        rows.push(row);
    }
    rows
}

/// A labelled figure: `PREFILL 2K` / `2,220.7 tok/s` / caption.
struct Block {
    label: String,
    value: String,
    caption: String,
}

fn block_rows(blocks: &[Block], width: usize) -> Vec<Row> {
    let end = width - MARGIN;
    let span = end - MARGIN;
    if width < 96 && blocks.len() > 2 {
        let mut rows = block_rows(&blocks[..2], width);
        rows.push(Row::new());
        rows.extend(block_rows(&blocks[2..], width));
        return rows;
    }
    let starts: Vec<usize> = if width >= 96 {
        [0, 40, 73].iter().map(|f| MARGIN + span * f / 106).collect()
    } else {
        vec![MARGIN, MARGIN + span / 2 + 1]
    };
    let line = |cell: &dyn Fn(&Block) -> (String, Tone)| {
        let mut row = Row::new();
        for (i, block) in blocks.iter().enumerate() {
            let stop = starts.get(i + 1).map_or(end, |next| next - 2);
            let (text, tone) = cell(block);
            row = row
                .at(starts[i])
                .text(theme::clip(&text, stop - starts[i]), tone);
        }
        row
    };
    vec![
        line(&|b| (b.label.clone(), MUTED)),
        line(&|b| (b.value.clone(), STRONG)),
        line(&|b| (b.caption.clone(), MUTED)),
    ]
}

/// `56.7 / 121.6 GiB` and `65.0 GiB free`.
fn memory_block(view: &BenchView) -> Block {
    let Some(memory) = view.memory.as_ref().filter(|memory| memory.total_bytes > 0) else {
        return Block { label: "UNIFIED MEMORY".into(), value: "—".into(), caption: String::new() };
    };
    let mut caption = format!("{:.1} GiB free", memory.available_bytes as f64 / GIB);
    if let Some(rss) = view.rss_mib {
        caption.push_str(&format!(" · RSS {rss} MiB"));
    }
    Block {
        label: "UNIFIED MEMORY".into(),
        value: format!(
            "{:.1} / {:.1} GiB",
            memory.used_bytes as f64 / GIB,
            memory.total_bytes as f64 / GIB
        ),
        caption,
    }
}

/// GPU power with its efficiency, saying which measurement it came from;
/// a run summary when the server reports no power at all.
fn power_block(
    view: &BenchView,
    decode_tok_s: f64,
    energy: &EnergyAgg,
    took_ms: f64,
    output_total: usize,
) -> Block {
    let integrated = energy.is_integrated();
    let watts = energy
        .watts
        .or_else(|| view.gpu_power_mw.map(|mw| f64::from(mw) / 1000.0))
        .filter(|watts| *watts > 0.0);
    match watts {
        Some(watts) => {
            let mut caption = if let Some(eff) = energy.tok_per_j.filter(|v| *v > 0.0) {
                format!("{eff:.2} GPU tok/J · NVML")
            } else if !integrated && decode_tok_s > 0.0 {
                format!("{:.2} GPU tok/J · snapshot", decode_tok_s / watts)
            } else if integrated {
                "NVML".to_owned()
            } else {
                "snapshot".to_owned()
            };
            if let Some(joules) = energy.joules {
                caption.push_str(&format!(" · {joules:.1} J"));
            }
            Block {
                label: if integrated { "GPU ENERGY" } else { "GPU POWER" }.into(),
                value: format!("{watts:.1} W"),
                caption,
            }
        }
        None => Block {
            label: "RUN SUMMARY".into(),
            value: duration(took_ms),
            caption: match &view.output_hash {
                Some(hash) => format!("{output_total} tokens · hash {}", short_hash(hash)),
                None => format!("{output_total} output tokens"),
            },
        },
    }
}

fn prefill_value(prompt: usize, cached: usize, rate: f64) -> String {
    if prompt.saturating_sub(cached) == 0 {
        "Prefix cached".to_owned()
    } else {
        format!("{} tok/s", group_decimal(rate))
    }
}

/// `2,220.7`
fn group_decimal(value: f64) -> String {
    let text = format!("{value:.1}");
    let (whole, frac) = text.split_once('.').unwrap_or((&text, "0"));
    match whole.parse::<usize>() {
        Ok(n) => format!("{}.{frac}", group_count(n)),
        Err(_) => text,
    }
}

/// A results table: column titles, a rule, then rows.
struct Table {
    /// (title, width, right-aligned, tone)
    columns: Vec<(&'static str, usize, bool, Tone)>,
}

impl Table {
    fn row(&self, cells: &[String]) -> Row {
        let mut row = Row::new().gap(MARGIN + 1);
        for ((_, width, right, tone), text) in self.columns.iter().zip(cells) {
            let start = row.width();
            let text = theme::clip(text, *width);
            if *right {
                row = row.gap(width - theme::width(&text)).text(text, *tone);
            } else {
                row = row.text(text, *tone).at(start + width);
            }
        }
        row
    }

    fn rows(&self, body: Vec<Vec<String>>, end: usize) -> Vec<Row> {
        let titles: Vec<String> = self.columns.iter().map(|c| c.0.to_owned()).collect();
        let header = Table {
            columns: self.columns.iter().map(|&(t, w, r, _)| (t, w, r, MUTED)).collect(),
        };
        let mut rows = vec![header.row(&titles), rule(end)];
        rows.extend(body.iter().map(|cells| self.row(cells)));
        rows
    }
}

/// Workload / iteration table columns for the report width: the mockup's
/// at full width, dropping Status, Reused and TTFT as the terminal narrows.
fn result_table(first: &'static str, width: usize) -> (Table, [bool; 8]) {
    let wide = width >= 110;
    let roomy = width >= 86;
    let pick = |wide_w: usize, roomy_w: usize, narrow_w: usize| {
        if wide {
            wide_w
        } else if roomy {
            roomy_w
        } else {
            narrow_w
        }
    };
    let keep = [true, roomy, true, true, true, roomy, width >= 72, true];
    let spec: [(&'static str, usize, bool, Tone); 8] = [
        (first, pick(14, 12, 11), false, FG),
        ("Status", pick(9, 7, 7), false, FG),
        (if roomy { "Context start → end" } else { "Context" }, pick(19, 21, 16), true, FG),
        ("Prefill/s", pick(14, 11, 10), true, ACCENT),
        ("Decode/s", pick(13, 10, 9), true, ACCENT),
        ("Reused", pick(11, 8, 8), true, FG),
        ("TTFT", pick(12, 8, 8), true, FG),
        ("Total", pick(12, 8, 8), true, FG),
    ];
    let columns = spec.into_iter().zip(keep).filter(|(_, k)| *k).map(|(c, _)| c).collect();
    (Table { columns }, keep)
}

fn pick(cells: [String; 8], keep: [bool; 8]) -> Vec<String> {
    cells.into_iter().zip(keep).filter(|(_, k)| *k).map(|(c, _)| c).collect()
}

fn suite_rows(view: &BenchView, suite: &SuiteSummary, width: usize) -> Vec<Row> {
    let end = width - MARGIN;
    let mut rows = decode_rows(
        &[&suite.code, &suite.prose].map(|w| DecodeLine {
            label: w.label.to_uppercase(),
            tok_s: w.decode_tok_s,
            tok_step: w.mean_k,
            accept: w.accept_rate_pct,
        }),
        width,
    );
    if suite.iters > 1 {
        rows.push(Row::new());
        rows.push(Row::new().gap(14).text(
            format!(
                "best {:.1} tok/s code · {:.1} tok/s prose",
                suite.code.decode_best, suite.prose.decode_best
            ),
            MUTED,
        ));
    }
    rows.extend([Row::new(), rule(end), Row::new()]);

    let prefill = &suite.prefill;
    let took_ms = prefill.took_ms + suite.code.took_ms + suite.prose.took_ms;
    let output_total = (prefill.output_tokens + suite.code.output_tokens + suite.prose.output_tokens)
        * suite.iters.max(1);
    // Code and Prose are aggregated independently upstream; never mix their energy here.
    let energy = EnergyAgg {
        joules: suite.code.decode_gpu_joules.or(suite.prose.decode_gpu_joules),
        watts: suite.code.decode_gpu_watts.or(suite.prose.decode_gpu_watts),
        tok_per_j: suite.code.gpu_tok_per_j.or(suite.prose.gpu_tok_per_j),
    };
    rows.extend(block_rows(
        &[
            Block {
                label: "PREFILL 2K".into(),
                value: prefill_value(prefill.prompt_tokens, prefill.cached_tokens, prefill.prefill_tok_s),
                caption: format!(
                    "Cold · {} tokens · {} reused",
                    group_count(prefill.prompt_tokens),
                    group_count(prefill.cached_tokens)
                ),
            },
            power_block(view, suite.code.decode_tok_s, &energy, took_ms, output_total),
            memory_block(view),
        ],
        width,
    ));
    rows.push(Row::new());
    rows.push(theme::strip("WORKLOADS", &run_detail(view), MARGIN, end));
    rows.push(Row::new());
    let (table, keep) = result_table("Workload", width);
    let n = suite.iters.max(1) as f64;
    let body = [&suite.prefill, &suite.code, &suite.prose]
        .into_iter()
        .map(|w| {
            let decode = if w.output_tokens > 1 { rate_cell(w.decode_tok_s) } else { "—".into() };
            pick(
                [
                    w.label.to_owned(),
                    "Done".into(),
                    ctx_range(w.prompt_tokens, w.output_tokens),
                    rate_cell(w.prefill_tok_s),
                    decode,
                    group_count(w.cached_tokens),
                    duration(w.ttft_ms),
                    duration(w.took_ms / n),
                ],
                keep,
            )
        })
        .collect();
    rows.extend(table.rows(body, end));
    rows
}

fn single_rows(view: &BenchView, width: usize) -> Vec<Row> {
    let end = width - MARGIN;
    let runs = &view.iterations;
    let n = runs.len();
    let mean = |field: fn(&IterStat) -> f64| runs.iter().map(field).sum::<f64>() / (n.max(1) as f64);
    let decode = mean(|s| s.decode_tok_s);
    let mut rows = decode_rows(
        &[DecodeLine {
            label: "PROMPT".into(),
            tok_s: decode,
            tok_step: mean(|s| s.mean_k),
            accept: mean(|s| s.accept_rate_pct),
        }],
        width,
    );
    if n > 1 {
        let best = runs.iter().map(|s| s.decode_tok_s).fold(0.0, f64::max);
        rows.push(Row::new());
        rows.push(Row::new().gap(14).text(format!("best {best:.1} tok/s across {n} iterations"), MUTED));
    }
    rows.extend([Row::new(), rule(end), Row::new()]);

    let prompt = shared_count(runs.iter().map(|s| s.prompt_tokens));
    let cached = shared_count(runs.iter().map(|s| s.cached_tokens));
    let prefill_caption = match view.cold_load_ms {
        Some(load) => format!("{prompt} prompt · cold load {}", duration(load)),
        None => format!("{prompt} prompt · {cached} reused"),
    };
    let took_ms: f64 = runs.iter().map(|s| s.took_ms).sum();
    let output_total: usize = runs.iter().map(|s| s.output_tokens).sum();
    let energy = EnergyAgg::from_iter(runs.iter());
    rows.extend(block_rows(
        &[
            Block {
                label: "PROMPT PROCESSING".into(),
                value: prefill_value(prompt, cached, mean(|s| s.prefill_tok_s)),
                caption: format!("{prefill_caption} · TTFT {}", duration(mean(|s| s.ttft_ms))),
            },
            power_block(view, decode, &energy, took_ms, output_total),
            memory_block(view),
        ],
        width,
    ));
    rows.push(Row::new());
    rows.push(theme::strip("ITERATIONS", &run_detail(view), MARGIN, end));
    rows.push(Row::new());
    let (table, keep) = result_table("Iter", width);
    let body = runs
        .iter()
        .enumerate()
        .map(|(i, s)| {
            let decode = if s.output_tokens > 1 { rate_cell(s.decode_tok_s) } else { "—".into() };
            pick(
                [
                    format!("#{}", i + 1),
                    "Done".into(),
                    ctx_range(s.prompt_tokens, s.output_tokens),
                    rate_cell(s.prefill_tok_s),
                    decode,
                    group_count(s.cached_tokens),
                    duration(s.ttft_ms),
                    duration(s.took_ms),
                ],
                keep,
            )
        })
        .collect();
    rows.extend(table.rows(body, end));
    rows
}

fn sweep_rows(sweep: &SweepReport, width: usize) -> Vec<Row> {
    let end = width - MARGIN;
    let detail = format!(
        "median of {} iter{}   ·   {} decode tokens",
        sweep.iters,
        if sweep.iters == 1 { "" } else { "s" },
        group_count(sweep.decode_tokens)
    );
    let mut rows = vec![theme::strip("CONTEXT SWEEP", &detail, MARGIN, end), Row::new()];
    let full = width >= 88;
    let wide = width >= 110;
    let w = |wide_w: usize, narrow_w: usize| if wide { wide_w } else { narrow_w };
    let mut columns = vec![
        ("Target", w(9, 8), true, STRONG),
        ("Context start → end", w(23, 20), true, FG),
        ("Prefill/s", w(12, 10), true, ACCENT),
        ("Decode/s", w(11, 9), true, ACCENT),
    ];
    if full {
        columns.extend([("GPU tok/J", w(11, 10), true, FG), ("Draft", w(9, 7), true, FG)]);
    }
    columns.extend([("Reused", w(9, 7), true, FG), ("TTFT", w(9, 7), true, FG), ("  Status", 8, false, FG)]);
    let table = Table { columns };
    let mut body_rows = Vec::new();
    for row in &sweep.rows {
        if let Some(reason) = &row.skipped_reason {
            let lead = table.row(&[group_count(row.target_ctx)]);
            let reason = clean(reason);
            let reason = reason.strip_prefix("skipped: ").unwrap_or(&reason);
            body_rows.push(lead.gap(4).text(format!("SKIPPED · {reason}"), WARN));
            continue;
        }
        let decode = if row.ctx_end > row.ctx_start { rate_cell(row.decode_tok_s) } else { "—".into() };
        let mut cells = vec![
            group_count(row.target_ctx),
            ctx_range(row.ctx_start, row.ctx_end.saturating_sub(row.ctx_start)),
            rate_cell(row.prefill_tok_s),
            decode,
        ];
        if full {
            cells.push(
                row.gpu_tok_per_j
                    .filter(|v| *v > 0.0)
                    .map_or("—".into(), |v| format!("{v:.2}")),
            );
            cells.push(if row.accept_rate_pct > 0.0 {
                format!("{:.1}%", row.accept_rate_pct)
            } else {
                "—".into()
            });
        }
        cells.extend([group_count(row.cached_tokens), duration(row.ttft_ms), "  done".into()]);
        body_rows.push(table.row(&cells));
    }
    let mut table_rows = table.rows(Vec::new(), end);
    table_rows.extend(body_rows);
    rows.extend(table_rows);
    rows
}

fn discover_models(
    connection: &HttpConnection,
    display_url: &str,
    prefer: Option<String>,
) -> Result<(String, Value), String> {
    let response = connection.get_json("/v1/models").map_err(|err| {
        format!(
            "Could not connect to {display_url} ({err}). Start bare serve <model> or run bare bench <model_dir_or_hf_repo> directly."
        )
    })?;
    let model = prefer
        .filter(|id| !id.is_empty())
        .or_else(|| {
            response["data"].as_array().and_then(|models| {
                models.iter().find_map(|model| {
                    model["id"]
                        .as_str()
                        .filter(|id| !id.is_empty())
                        .map(str::to_owned)
                })
            })
        })
        .ok_or_else(|| "no model ID found at /v1/models; specify --model <id>".to_owned())?;
    Ok((model, response))
}

fn chat_once(
    connection: &HttpConnection,
    model: &str,
    prompt: &str,
    max_tokens: usize,
    reasoning_effort: Option<&str>,
) -> Result<IterStat, String> {
    let mut request = json!({
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.0,
        "max_tokens": max_tokens,
        "stream": true,
        "stream_options": {"include_usage": true},
    });
    if let Some(effort) = reasoning_effort {
        request["reasoning_effort"] = json!(effort);
    }
    let started = Instant::now();
    let body = connection.post("/v1/chat/completions", &request)?;
    let mut reader = BufReader::new(body);
    let observation = read_observation(&mut reader, started)?;
    Ok(iter_from_observation(&observation))
}

fn read_observation(reader: &mut impl BufRead, started: Instant) -> Result<Observation, String> {
    let mut line = String::new();
    let mut data = String::new();
    let mut observation = Observation::default();
    while let Some(payload) = next_sse_payload(reader, &mut line, &mut data)? {
        let now_ms = started.elapsed().as_secs_f64() * 1000.0;
        let delta = &payload["choices"][0]["delta"];
        let text = delta["content"].as_str().unwrap_or("");
        let reasoning = delta["reasoning_content"].as_str().unwrap_or("");
        if !text.is_empty() || !reasoning.is_empty() {
            observation.first_token_ms.get_or_insert(now_ms);
            observation.last_token_ms = Some(now_ms);
        }
        apply_usage(&payload["usage"], &mut observation);
    }
    observation.took_ms = started.elapsed().as_secs_f64() * 1000.0;
    Ok(observation)
}

fn apply_usage(usage: &Value, observation: &mut Observation) {
    if let Some(counts) = usage.get("solospec") {
        observation.solospec = serde_json::from_value(counts.clone()).ok();
    }
    if let Some(count) = usage["prompt_tokens"].as_u64() {
        observation.prompt_tokens = count as usize;
    }
    if let Some(count) = usage["completion_tokens"].as_u64() {
        observation.completion_tokens = count as usize;
    }
    if let Some(count) = usage["prompt_tokens_details"]["cached_tokens"].as_u64() {
        observation.cached_tokens = count as usize;
    }
    if let Some(value) = finite(usage["ttft_ms"].as_f64()) {
        observation.server_ttft_ms = Some(value);
    }
    if let Some(value) = finite(usage["decode_tok_s"].as_f64()) {
        observation.server_decode_tok_s = Some(value);
    }
    if let Some(value) = finite(usage["accept_rate_pct"].as_f64()) {
        observation.accept_rate_pct = Some(value);
    }
    if let Some(value) = finite(usage["mean_k"].as_f64()) {
        observation.mean_k = Some(value);
    }
    // Time-integrated NVML energy from `bare serve`. All four fields travel together, but
    // each is validated independently so a partial/old payload degrades to the snapshot
    // path instead of mislabelling a diagnostic estimate as integrated energy.
    if let Some(value) = finite_positive(usage["decode_gpu_joules"].as_f64()) {
        observation.decode_gpu_joules = Some(value);
    }
    if let Some(value) = finite_positive(usage["decode_gpu_watts"].as_f64()) {
        observation.decode_gpu_watts = Some(value);
    }
    if let Some(value) = finite_positive(usage["gpu_tok_per_j"].as_f64()) {
        observation.gpu_tok_per_j = Some(value);
    }
    if let Some(method) = usage["gpu_energy_method"].as_str() {
        observation.gpu_energy_method = Some(method.to_owned());
    }
}

fn finite(value: Option<f64>) -> Option<f64> {
    value.filter(|number| number.is_finite())
}

fn finite_positive(value: Option<f64>) -> Option<f64> {
    finite(value).filter(|number| *number > 0.0)
}

fn iter_from_observation(observation: &Observation) -> IterStat {
    let ttft_ms = observation
        .server_ttft_ms
        .or(observation.first_token_ms)
        .unwrap_or(observation.took_ms);
    let decode_tok_s = observation
        .server_decode_tok_s
        .unwrap_or_else(|| fallback_decode(observation));
    IterStat {
        solospec: observation.solospec,
        prompt_tokens: observation.prompt_tokens,
        cached_tokens: observation.cached_tokens,
        output_tokens: observation.completion_tokens,
        decode_tok_s,
        ttft_ms,
        took_ms: observation.took_ms,
        prefill_tok_s: new_prompt_prefill(
            observation.prompt_tokens,
            observation.cached_tokens,
            ttft_ms,
        ),
        accept_rate_pct: observation.accept_rate_pct.unwrap_or(0.0),
        mean_k: observation.mean_k.unwrap_or(0.0),
        decode_gpu_joules: observation.decode_gpu_joules,
        decode_gpu_watts: observation.decode_gpu_watts,
        gpu_tok_per_j: observation.gpu_tok_per_j,
        gpu_energy_method: observation.gpu_energy_method.clone(),
    }
}

fn fallback_decode(observation: &Observation) -> f64 {
    match (observation.first_token_ms, observation.last_token_ms) {
        (Some(first), Some(last)) if observation.completion_tokens > 1 && last > first => {
            (observation.completion_tokens - 1) as f64 / ((last - first) / 1000.0)
        }
        _ => 0.0,
    }
}

fn new_prompt_prefill(prompt: usize, cached: usize, ttft_ms: f64) -> f64 {
    if prompt > cached && ttft_ms > 0.0 {
        (prompt - cached) as f64 / (ttft_ms / 1000.0)
    } else {
        0.0
    }
}

/// Adds the mean `accepted_per_round` of a local run. Runs without rounds leave no key.
pub(crate) fn set_accepted_per_round(json: &mut Value, runs: &[f64]) {
    if let Some(mean) = mean_opt(runs) {
        json["accepted_per_round"] = json!(mean);
    }
}

/// Mean of the present values, or `None` when the server never reported the field.
fn mean_opt(values: &[f64]) -> Option<f64> {
    if values.is_empty() {
        None
    } else {
        Some(values.iter().sum::<f64>() / values.len() as f64)
    }
}

/// Per-workload energy never borrows from another workload: only `runs` (Code or Prose,
/// never both) contribute. Joules are summed into a workload total, watts and tok/J are
/// means across that workload's iterations, and tok/J is cross-checked as total decoded
/// tokens divided by total Joules.
fn aggregate_energy(runs: &[IterStat]) -> (Option<f64>, Option<f64>, Option<f64>) {
    let joules: Vec<f64> = runs.iter().filter_map(|r| r.decode_gpu_joules).collect();
    let watts: Vec<f64> = runs.iter().filter_map(|r| r.decode_gpu_watts).collect();
    let tok_per_j: Vec<f64> = runs.iter().filter_map(|r| r.gpu_tok_per_j).collect();
    let joules_total: f64 = joules.iter().sum();
    let decoded: usize = runs
        .iter()
        .filter(|r| r.decode_gpu_joules.is_some())
        .map(|r| r.output_tokens.saturating_sub(1))
        .sum();
    // Prefer the server's own per-request ratio; fall back to total decoded tokens over
    // total Joules when an older server only supplied the two raw energy fields.
    let efficiency = mean_opt(&tok_per_j).or_else(|| {
        if joules_total > 0.0 && decoded > 0 {
            Some(decoded as f64 / joules_total)
        } else {
            None
        }
    });
    (
        (!joules.is_empty()).then_some(joules_total),
        mean_opt(&watts),
        efficiency,
    )
}

fn average_workload(
    label: &'static str,
    is_prefill_only: bool,
    runs: &[IterStat],
) -> WorkloadAvg {
    let n = runs.len().max(1) as f64;
    let mean = |field: fn(&IterStat) -> f64| runs.iter().map(field).sum::<f64>() / n;
    let (decode_gpu_joules, decode_gpu_watts, gpu_tok_per_j) = aggregate_energy(runs);
    let gpu_energy_method = runs
        .iter()
        .find_map(|r| r.gpu_energy_method.clone())
        .or_else(|| {
            if gpu_tok_per_j.is_some() {
                Some("nvml_integrated".to_owned())
            } else {
                None
            }
        });
    WorkloadAvg {
        solospec: runs
            .iter()
            .filter_map(|s| s.solospec)
            .reduce(SoloSpecStats::combine),
        label,
        is_prefill_only,
        prompt_tokens: shared_count(runs.iter().map(|r| r.prompt_tokens)),
        cached_tokens: shared_count(runs.iter().map(|r| r.cached_tokens)),
        output_tokens: shared_count(runs.iter().map(|r| r.output_tokens)),
        decode_tok_s: mean(|r| r.decode_tok_s),
        decode_best: runs.iter().map(|r| r.decode_tok_s).fold(0.0, f64::max),
        prefill_tok_s: mean(|r| r.prefill_tok_s),
        ttft_ms: mean(|r| r.ttft_ms),
        took_ms: runs.iter().map(|r| r.took_ms).sum::<f64>(),
        accept_rate_pct: mean(|r| r.accept_rate_pct),
        mean_k: mean(|r| r.mean_k),
        decode_gpu_joules,
        decode_gpu_watts,
        gpu_tok_per_j,
        gpu_energy_method,
    }
}

#[allow(clippy::too_many_arguments)]
fn view_from_http_suite(
    opts: &HttpBench,
    endpoint: &str,
    model: &str,
    prefill_runs: Vec<IterStat>,
    code_runs: Vec<IterStat>,
    prose_runs: Vec<IterStat>,
    snapshot: Option<&MonitorSnapshot>,
    iters: usize,
    mut provenance: Provenance,
) -> BenchView {
    let prefill = average_workload("Prefill 2K", true, &prefill_runs);
    let code = average_workload("Code", false, &code_runs);
    let prose = average_workload("Prose", false, &prose_runs);
    let spec = code.mean_k > 0.0
        || code.accept_rate_pct > 0.0
        || prose.mean_k > 0.0
        || prose.accept_rate_pct > 0.0;
    let took_ms = prefill.took_ms + code.took_ms + prose.took_ms;
    let tok_tag = format!("{} tok", opts.tokens);
    provenance.spec |= spec;
    provenance.solospec_loaded |= snapshot.is_some_and(|s| s.solospec_loaded);
    provenance.record_solospec(prefill_runs.iter().chain(&code_runs).chain(&prose_runs));
    let mut json = json!({
        "model": model,
        "endpoint": endpoint,
        "spec": spec,
        "warmup": opts.warmup,
        "iters": iters,
        "prompt_tokens": prefill.prompt_tokens,
        "cached_tokens": prefill.cached_tokens,
        "completion_tokens": code.output_tokens,
        "ttft_ms": prefill.ttft_ms,
        "prefill_tok_s": prefill.prefill_tok_s,
        "prefill_2k_tok_s": prefill.prefill_tok_s,
        "prefill_2k_ttft_ms": prefill.ttft_ms,
        "prefill_2k_tokens": prefill.prompt_tokens,
        "decode_tok_s": code.decode_tok_s,
        "decode_tok_s_best": code.decode_best,
        "code_decode_tok_s": code.decode_tok_s,
        "code_mean_k": code.mean_k,
        "code_accept_rate_pct": code.accept_rate_pct,
        "prose_decode_tok_s": prose.decode_tok_s,
        "prose_mean_k": prose.mean_k,
        "prose_accept_rate_pct": prose.accept_rate_pct,
        "code_decode_gpu_joules": code.decode_gpu_joules,
        "code_decode_gpu_watts": code.decode_gpu_watts,
        "code_gpu_tok_per_j": code.gpu_tok_per_j,
        "prose_decode_gpu_joules": prose.decode_gpu_joules,
        "prose_decode_gpu_watts": prose.decode_gpu_watts,
        "prose_gpu_tok_per_j": prose.gpu_tok_per_j,
        "gpu_tok_per_j": code.gpu_tok_per_j.or(prose.gpu_tok_per_j),
        "mean_k": code.mean_k,
        "accept_rate_pct": code.accept_rate_pct,
        "took_ms": took_ms,
        "ctx_start": prefill.prompt_tokens,
        "ctx_end": prefill.prompt_tokens + prefill.output_tokens,
        "workloads": json!([
            workload_json(&prefill),
            workload_json(&code),
            workload_json(&prose),
        ]),
    });
    merge_json(&mut json, provenance.as_json());
    let integrated = code.gpu_tok_per_j.is_some()
        || code.decode_gpu_watts.is_some()
        || prose.gpu_tok_per_j.is_some()
        || prose.decode_gpu_watts.is_some();
    let has_snapshot = snapshot.and_then(|shot| shot.gpu_power_mw).is_some();
    merge_json(&mut json, energy_provenance(integrated, has_snapshot));
    BenchView {
        model_id: clean(display_model(model)),
        mode_summary: join_mode(endpoint, &[&tok_tag], opts.warmup, iters),
        iterations: Vec::new(),
        suite: Some(SuiteSummary {
            prefill,
            code,
            prose,
            iters,
        }),
        sweep: None,
        provenance,
        memory: snapshot.and_then(memory_from_snapshot),
        rss_mib: None,
        gpu_power_mw: snapshot.and_then(|shot| shot.gpu_power_mw),
        cold_load_ms: None,
        output_hash: None,
        emit_json: opts.json && opts.json_out.is_none(),
        json,
    }
}

pub(crate) fn single_json(
    samples: &[IterStat],
    warmup: usize,
    provenance: &mut Provenance,
) -> Value {
    let n = samples.len().max(1) as f64;
    let mean = |field: fn(&IterStat) -> f64| samples.iter().map(field).sum::<f64>() / n;
    let prompt_tokens = samples
        .last()
        .map(|sample| sample.prompt_tokens)
        .unwrap_or(0);
    let cached_tokens = samples
        .last()
        .map(|sample| sample.cached_tokens)
        .unwrap_or(0);
    let completion_tokens = samples
        .iter()
        .map(|sample| sample.output_tokens)
        .sum::<usize>()
        / samples.len().max(1);
    let decode_best = samples
        .iter()
        .map(|sample| sample.decode_tok_s)
        .fold(0.0, f64::max);
    let spec = samples
        .iter()
        .any(|sample| sample.mean_k > 0.0 || sample.accept_rate_pct > 0.0);
    let took_ms = samples.iter().map(|sample| sample.took_ms).sum::<f64>();
    let joules: Vec<f64> = samples.iter().filter_map(|s| s.decode_gpu_joules).collect();
    let watts: Vec<f64> = samples.iter().filter_map(|s| s.decode_gpu_watts).collect();
    let tok_per_j: Vec<f64> = samples.iter().filter_map(|s| s.gpu_tok_per_j).collect();
    let mean_joules = mean_opt(&joules);
    let mean_watts = mean_opt(&watts);
    let mean_tok_per_j = mean_opt(&tok_per_j);
    provenance.spec |= spec;
    provenance.record_solospec(samples.iter());
    let mut json = json!({
        "warmup": warmup,
        "iters": samples.len(),
        "prompt_tokens": prompt_tokens,
        "cached_tokens": cached_tokens,
        "completion_tokens": completion_tokens,
        "ttft_ms": mean(|sample| sample.ttft_ms),
        "prefill_tok_s": mean(|sample| sample.prefill_tok_s),
        "decode_tok_s": mean(|sample| sample.decode_tok_s),
        "decode_tok_s_best": decode_best,
        "mean_k": mean(|sample| sample.mean_k),
        "accept_rate_pct": mean(|sample| sample.accept_rate_pct),
        "took_ms": took_ms,
        "ctx_start": prompt_tokens,
        "ctx_end": prompt_tokens + completion_tokens,
        "decode_gpu_joules": mean_joules,
        "decode_gpu_watts": mean_watts,
        "gpu_tok_per_j": mean_tok_per_j,
        "samples": samples.iter().map(iter_json).collect::<Vec<_>>(),
    });
    merge_json(&mut json, provenance.as_json());
    json
}

fn view_from_http(
    opts: &HttpBench,
    endpoint: &str,
    model: &str,
    samples: Vec<IterStat>,
    snapshot: Option<&MonitorSnapshot>,
    iters: usize,
    mut provenance: Provenance,
) -> BenchView {
    provenance.solospec_loaded |= snapshot.is_some_and(|s| s.solospec_loaded);
    let mut json = single_json(&samples, opts.warmup, &mut provenance);
    json["endpoint"] = json!(endpoint);
    let integrated = runs_have_integrated(&samples);
    let has_snapshot = snapshot.and_then(|shot| shot.gpu_power_mw).is_some();
    merge_json(&mut json, energy_provenance(integrated, has_snapshot));
    BenchView {
        model_id: clean(display_model(model)),
        mode_summary: join_mode(endpoint, &[], opts.warmup, iters),
        iterations: samples,
        suite: None,
        sweep: None,
        provenance,
        memory: snapshot.and_then(memory_from_snapshot),
        rss_mib: None,
        gpu_power_mw: snapshot.and_then(|shot| shot.gpu_power_mw),
        cold_load_ms: None,
        output_hash: None,
        emit_json: opts.json && opts.json_out.is_none(),
        json,
    }
}

fn memory_from_snapshot(snapshot: &MonitorSnapshot) -> Option<MemoryStats> {
    let memory = snapshot
        .memory
        .as_ref()
        .filter(|memory| memory.total_bytes > 0)?;
    let available = memory.available_bytes.min(memory.total_bytes);
    Some(MemoryStats {
        used_bytes: memory.total_bytes - available,
        total_bytes: memory.total_bytes,
        available_bytes: available,
    })
}

fn host_memory() -> Option<MemoryStats> {
    let info = HostMemInfo::read_proc_meminfo().ok()?;
    let total = info.mem_total_bytes;
    if total == 0 {
        return None;
    }
    let available = info.mem_available_bytes.min(total);
    Some(MemoryStats {
        used_bytes: total - available,
        total_bytes: total,
        available_bytes: available,
    })
}

fn rss_mib() -> Option<u64> {
    let status = std::fs::read_to_string("/proc/self/status").ok()?;
    for line in status.lines() {
        let Some(rest) = line.strip_prefix("VmRSS:") else {
            continue;
        };
        let kb: u64 = rest.split_whitespace().next()?.parse().ok()?;
        return Some(kb / 1024);
    }
    None
}

fn sample_gpu_power_mw() -> Option<u32> {
    #[cfg(target_os = "linux")]
    {
        bare_server::GpuPowerReader::milliwatts()
    }
    #[cfg(not(target_os = "linux"))]
    {
        None
    }
}

/// Aggregated energy for one workload or one single-prompt run.
struct EnergyAgg {
    joules: Option<f64>,
    watts: Option<f64>,
    tok_per_j: Option<f64>,
}

impl EnergyAgg {
    fn from_iter<'a>(runs: impl Iterator<Item = &'a IterStat>) -> Self {
        let runs: Vec<&IterStat> = runs.collect();
        Self {
            joules: mean_opt(
                &runs
                    .iter()
                    .filter_map(|sample| sample.decode_gpu_joules)
                    .collect::<Vec<_>>(),
            ),
            watts: mean_opt(
                &runs
                    .iter()
                    .filter_map(|sample| sample.decode_gpu_watts)
                    .collect::<Vec<_>>(),
            ),
            tok_per_j: mean_opt(
                &runs
                    .iter()
                    .filter_map(|sample| sample.gpu_tok_per_j)
                    .collect::<Vec<_>>(),
            ),
        }
    }

    fn is_integrated(&self) -> bool {
        self.joules.is_some() || self.watts.is_some() || self.tok_per_j.is_some()
    }
}

fn shared_count(values: impl Iterator<Item = usize>) -> usize {
    let values: Vec<usize> = values.collect();
    if values.is_empty() {
        0
    } else if values.iter().all(|value| *value == values[0]) {
        values[0]
    } else {
        values.iter().sum::<usize>() / values.len()
    }
}

fn short_hash(hash: &str) -> &str {
    let mut end = hash.len();
    for (index, (byte, _)) in hash.char_indices().enumerate() {
        if index == 12 {
            end = byte;
            break;
        }
    }
    &hash[..end]
}

fn ctx_range(prompt_tokens: usize, completion_tokens: usize) -> String {
    format!(
        "{} → {}",
        group_count(prompt_tokens),
        group_count(prompt_tokens.saturating_add(completion_tokens))
    )
}

fn rate_cell(rate: f64) -> String {
    if rate > 0.0 {
        group_decimal(rate)
    } else {
        "—".to_owned()
    }
}

fn clean(text: &str) -> String {
    text.chars().filter(|ch| !ch.is_control()).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn server_bench_identifies_mixed_qwen4() {
        let config = serde_json::json!({
            "model_type": "qwen4_moe",
            "quantization_config": {
                "quant_algo": "MIXED_PRECISION", "quant_method": "modelopt",
                "quantized_layers": {
                    "model.language_model.layers.0.mlp.experts": {"quant_algo": "NVFP4"},
                    "model.language_model.layers.0.linear_attn.in_proj_a": {"quant_algo": "FP8_PER_CHANNEL_PER_TOKEN"}
                }
            }
        });
        assert_eq!(quant_from_config(&config), "NVFP4 + FP8 + BF16");
    }

    #[test]
    fn sweep_skips_qwen_prompt_overflow_but_surfaces_other_errors() {
        assert!(is_context_length_error("HTTP 400: prompt length 8192 outside 1..=4096"));
        assert!(!is_context_length_error("invalid prompt length field"));
        assert!(!is_context_length_error("token ID outside 1..=4096"));
    }
    use crate::theme::ThemeName;

    #[test]
    fn local_json_adds_accepted_per_round_only_with_rounds() {
        let mut json = json!({"mean_k": 63.0, "accept_rate_pct": 3.8});
        set_accepted_per_round(&mut json, &[]);
        assert!(json.get("accepted_per_round").is_none());
        set_accepted_per_round(&mut json, &[2.0, 3.0]);
        assert_eq!(json, json!({"mean_k": 63.0, "accept_rate_pct": 3.8, "accepted_per_round": 2.5}));
    }

    fn sample(decode: f64, mean_k: f64, accept: f64, cached: usize) -> IterStat {
        IterStat {
            prompt_tokens: 42,
            cached_tokens: cached,
            output_tokens: 128,
            decode_tok_s: decode,
            ttft_ms: 75.0,
            took_ms: 1000.0,
            prefill_tok_s: if cached >= 42 { 0.0 } else { 426.666 },
            accept_rate_pct: accept,
            mean_k,
            solospec: None,
            decode_gpu_joules: None,
            decode_gpu_watts: None,
            gpu_tok_per_j: None,
            gpu_energy_method: None,
        }
    }

    fn view(iterations: Vec<IterStat>, power: Option<u32>, local: bool) -> BenchView {
        BenchView {
            model_id: "fixture-model".into(),
            mode_summary: if local {
                "local · warmup 1 · 1 iter".into()
            } else {
                "http://127.0.0.1:8080 · warmup 0 · 1 iter".into()
            },
            iterations,
            suite: None,
            sweep: None,
            provenance: Provenance::new("fixture-model".into(), "NVFP4".into(), false, Some(262_144)),
            memory: Some(MemoryStats {
                used_bytes: 76 << 30,
                total_bytes: 128 << 30,
                available_bytes: 52 << 30,
            }),
            rss_mib: local.then_some(4096),
            gpu_power_mw: power,
            cold_load_ms: local.then_some(1500.0),
            output_hash: local.then_some("abcdef0123456789".into()),
            emit_json: false,
            json: json!({"decode_tok_s": 146.0}),
        }
    }

    fn plain(view: &BenchView, width: usize) -> String {
        format_report(view, false, width)
    }

    #[test]
    fn solospec_bench_totals_measured_samples_without_linear_drafter_label() {
        let opts = HttpBench {
            url: "http://localhost".into(),
            api_key: None,
            model: None,
            prompt: Some("hi".into()),
            ctx_sizes: vec![],
            max_ctx: None,
            tokens: 64,
            warmup: 1,
            iters: 2,
            reasoning_effort: None,
            json: false,
            json_out: None,
        };
        let mut obs = Observation::default();
        apply_usage(&json!({"completion_tokens":64,"solospec":{
            "proposed":217,"accepted":55,"trees":7,"sampled":false
        }}), &mut obs);
        let provenance = Provenance::new("Qwen3.8".into(), "NVFP4".into(), false, None);
        let report = view_from_http(
            &opts,
            &opts.url,
            "Qwen3.8",
            vec![iter_from_observation(&obs); 2],
            None,
            2,
            provenance.clone(),
        );
        let text = plain(&report, 80);
        assert!(text.contains("SoloSpec") && text.contains("110/434 nodes · 14 trees"), "{text}");
        assert!(!text.contains("DFlash2"));
        assert_eq!(report.json["spec"], true);
        assert_eq!(report.json["solospec"]["trees"], 14);
        assert_eq!(report.json["samples"][0]["solospec"]["accepted"], 55);

        let snapshot: MonitorSnapshot = serde_json::from_value(json!({
            "instance_id":"mock", "sample_ms":1, "model":"Qwen3.8", "output_tokens_total":0,
            "active_requests":0, "queued_requests":0, "recent_requests":[], "solospec_loaded":true
        })).unwrap();
        let missing = view_from_http(
            &opts,
            &opts.url,
            "Qwen3.8",
            vec![iter_from_observation(&Observation::default())],
            Some(&snapshot),
            1,
            provenance,
        );
        let header = plain(&missing, 92);
        assert!(header.contains("SoloSpec loaded"), "{header}");
        assert!(!header.contains("no proposals"));
        assert_eq!(missing.json["drafter"], "solospec");
        assert!(missing.json["solospec"].is_null());
    }

    #[test]
    fn iteration_table_matches_the_monitor_columns() {
        let text = plain(&view(vec![sample(146.0, 0.0, 0.0, 0)], None, true), 100);
        assert!(text.contains("Context start → end"), "{text}");
        assert!(text.contains("Prefill/s"), "{text}");
        assert!(text.contains("Decode/s"), "{text}");
        assert!(text.contains("42 → 170"), "{text}");
        assert!(text.contains("426.7"), "{text}");
        assert!(text.contains("146.0"), "{text}");
        assert!(text.contains("75ms"), "{text}");
        assert!(text.contains("fixture-model"), "{text}");
        assert!(text.contains("NVFP4   ·   "), "{text}");
        assert!(text.contains("bare v0.12.0"), "{text}");
        assert!(!text.contains('\u{1b}'));
        assert!(!text.contains("BARE_BENCH_JSON"));
    }

    #[test]
    fn suite_renders_code_prose_and_2k_prefill_tiles_and_table() {
        let opts = HttpBench {
            url: "http://127.0.0.1:8080".into(),
            api_key: None,
            model: None,
            prompt: None,
            ctx_sizes: Vec::new(),
            max_ctx: None,
            tokens: 256,
            warmup: 0,
            iters: 1,
            reasoning_effort: None,
            json: false,
            json_out: None,
        };
        let prefill = vec![IterStat {
            solospec: None,
            prompt_tokens: 2088,
            cached_tokens: 0,
            output_tokens: 1,
            decode_tok_s: 0.0,
            ttft_ms: 1450.0,
            took_ms: 1460.0,
            prefill_tok_s: 1440.0,
            accept_rate_pct: 0.0,
            mean_k: 0.0,
            decode_gpu_joules: None,
            decode_gpu_watts: None,
            gpu_tok_per_j: None,
            gpu_energy_method: None,
        }];
        let code = vec![IterStat {
            solospec: None,
            prompt_tokens: 58,
            cached_tokens: 0,
            output_tokens: 256,
            decode_tok_s: 162.1,
            ttft_ms: 90.0,
            took_ms: 1670.0,
            prefill_tok_s: 644.4,
            accept_rate_pct: 90.1,
            mean_k: 5.24,
            decode_gpu_joules: None,
            decode_gpu_watts: None,
            gpu_tok_per_j: None,
            gpu_energy_method: None,
        }];
        let prose = vec![IterStat {
            solospec: None,
            prompt_tokens: 54,
            cached_tokens: 0,
            output_tokens: 256,
            decode_tok_s: 67.4,
            ttft_ms: 88.0,
            took_ms: 3880.0,
            prefill_tok_s: 613.6,
            accept_rate_pct: 51.0,
            mean_k: 1.94,
            decode_gpu_joules: None,
            decode_gpu_watts: None,
            gpu_tok_per_j: None,
            gpu_energy_method: None,
        }];
        let mut report = view_from_http_suite(
            &opts,
            "http://127.0.0.1:8080",
            "qwen4-live",
            prefill,
            code,
            prose,
            None,
            1,
            Provenance::new("qwen4-live".into(), "NVFP4".into(), true, Some(262_144)),
        );
        report.memory = Some(MemoryStats {
            used_bytes: 57 << 30,
            total_bytes: 121 << 30,
            available_bytes: 64 << 30,
        });
        report.gpu_power_mw = Some(11_200);
        let text = plain(&report, 92);
        assert!(text.contains("CODE"), "{text}");
        assert!(text.contains("PROSE"), "{text}");
        assert!(text.contains("PREFILL 2K"), "{text}");
        assert!(text.contains("GPU POWER"), "{text}");
        assert!(text.contains("162.1 tok/s"), "{text}");
        assert!(text.contains("67.4 tok/s"), "{text}");
        assert!(text.contains("1,440.0 tok/s"), "{text}");
        assert!(text.contains("WORKLOADS"), "{text}");
        assert!(text.contains("Prefill 2K"), "{text}");
        assert!(text.contains("Code"), "{text}");
        assert!(text.contains("Prose"), "{text}");
        // Every result row states the exact measured context window.
        assert!(text.contains("2,088 → 2,089"), "{text}");
        assert!(text.contains("58 → 314"), "{text}");
        assert!(text.contains("54 → 310"), "{text}");
    }

    #[test]
    fn ctx_size_parsing_accepts_k_suffixes_and_exact_integers() {
        assert_eq!(
            parse_ctx_sizes("2k,8K,32k,64k,128k,4096").unwrap(),
            vec![2048, 8192, 32768, 65536, 131072, 4096]
        );
        assert_eq!(parse_ctx_sizes("1k, 1k ,2048").unwrap(), vec![1024, 2048]);
        for bad in ["", "0", "0k", "1.5k", "abc", "2k,,8k", "-1", "1kk"] {
            assert!(
                parse_ctx_sizes(bad).is_err(),
                "{bad:?} should be rejected by --ctx"
            );
        }
    }

    #[test]
    fn medians_use_the_middle_value_or_mean_of_two_middle_values() {
        assert_eq!(median_f64(&[10.0, 100.0, 20.0]), 20.0);
        assert_eq!(median_f64(&[10.0, 20.0, 100.0, 200.0]), 60.0);
        assert_eq!(median_usize(&[3, 1, 2]), 2);
        assert_eq!(median_usize(&[4, 1, 3, 2]), 2);
        assert_eq!(median_f64(&[]), 0.0);
    }

    #[test]
    fn context_rows_state_exact_ranges_and_explain_skips() {
        let mut row = CtxRow {
            target_ctx: 2048,
            ctx_start: 2048,
            ctx_end: 2304,
            cached_tokens: 0,
            prefill_tok_s: 1421.3,
            ttft_ms: 1440.0,
            decode_tok_s: 146.0,
            accept_rate_pct: 92.1,
            mean_k: 5.2,
            decode_gpu_joules: Some(64.3),
            decode_gpu_watts: Some(36.8),
            gpu_tok_per_j: Some(3.97),
            iters: 3,
            skipped_reason: None,
            samples: Vec::new(),
        };
        let skipped = CtxRow::skipped(
            262_144,
            "skipped: 262,144 + 256 exceeds max context 262,144".into(),
        );
        let mut report = view(Vec::new(), None, false);
        report.sweep = Some(SweepReport {
            iters: 3,
            decode_tokens: 256,
            rows: vec![row.clone(), skipped],
        });
        let text = plain(&report, 120);
        assert!(text.contains("CONTEXT SWEEP"), "{text}");
        assert!(text.contains("Context start → end"), "{text}");
        assert!(text.contains("2,048 → 2,304"), "{text}");
        assert!(text.contains("1,421.3"), "{text}");
        assert!(text.contains("146.0"), "{text}");
        assert!(text.contains("92.1%"), "{text}");
        assert!(text.contains("262,144 + 256 exceeds max context 262,144"), "{text}");
        assert!(text.contains("SKIPPED"), "{text}");

        let json = row.as_json();
        assert_eq!(json["target_ctx"], json!(2048));
        assert_eq!(json["ctx_start"], json!(2048));
        assert_eq!(json["ctx_end"], json!(2304));
        assert_eq!(json["iters"], json!(3));
        assert!(json["skipped_reason"].is_null());
        assert!(json["samples"].is_array());
        row.cached_tokens = 7;
        let json = row.as_json();
        assert_eq!(json["cached_tokens"], json!(7));
    }

    #[test]
    fn iter_json_uses_server_usage_not_text_estimates() {
        let stat = IterStat {
            solospec: None,
            prompt_tokens: 86,
            cached_tokens: 0,
            output_tokens: 256,
            decode_tok_s: 100.0,
            ttft_ms: 90.0,
            took_ms: 2500.0,
            prefill_tok_s: 955.5,
            accept_rate_pct: 80.0,
            mean_k: 4.0,
            decode_gpu_joules: Some(2.55),
            decode_gpu_watts: Some(14.5),
            gpu_tok_per_j: Some(100.0),
            gpu_energy_method: Some("nvml_integrated".into()),
        };
        let json = iter_json(&stat);
        assert_eq!(json["ctx_start"], json!(86));
        assert_eq!(json["ctx_end"], json!(342));
        assert_eq!(json["completion_tokens"], json!(256));
        assert_eq!(json["decode_gpu_joules"], json!(2.55));
        assert_eq!(json["decode_gpu_watts"], json!(14.5));
        assert_eq!(json["gpu_tok_per_j"], json!(100.0));
        assert_eq!(json["gpu_energy_method"], json!("nvml_integrated"));
    }

    #[test]
    fn json_report_writes_pretty_output() {
        let path = std::env::temp_dir().join(format!(
            "bare-bench-json-{}-{}.json",
            std::process::id(),
            next_nonce()
        ));
        let text = format!("{}\n", path.display());
        let payload = json!({"hello": "world", "rows": [1, 2, 3]});
        write_json_file(text.trim(), &payload).unwrap();
        let contents = std::fs::read_to_string(&path).unwrap();
        assert!(contents.contains("\n  \"hello\": \"world\""));
        assert_eq!(serde_json::from_str::<Value>(&contents).unwrap(), payload);
        std::fs::remove_file(&path).ok();
    }

    #[test]
    fn tiles_cover_speculative_cached_and_power_states() {
        for width in [120, 80] {
            let spec = plain(
                &view(vec![sample(146.0, 4.74, 86.3, 0)], Some(36_800), false),
                width,
            );
            let decode = spec
                .lines()
                .find(|line| line.starts_with("   PROMPT ") && line.contains("tok/s"))
                .unwrap();
            assert!(decode.contains("146.0 tok/s"), "{spec}");
            assert!(decode.contains("4.74") && decode.contains("86.3%"), "{spec}");
            assert!(spec.contains("426.7 tok/s"), "{spec}");
            assert!(spec.contains("42 prompt · 0 reused"), "{spec}");
            assert!(spec.contains("36.8 W"), "{spec}");
            assert!(spec.contains("GPU tok/J · snapshot"), "{spec}");
            assert!(spec.contains("GPU POWER"), "{spec}");
            assert!(!spec.contains("RUN SUMMARY"), "{spec}");
            assert!(spec.lines().all(|line| line.chars().count() <= width), "{spec}");
        }

        let cached = plain(&view(vec![sample(10.0, 0.0, 0.0, 42)], None, false), 80);
        assert!(cached.contains("Prefix cached"));
        assert!(cached.contains("42 prompt · 42 reused"));
        assert!(cached.contains("RUN SUMMARY"));
        assert!(cached.contains("127.0.0.1"));
        assert!(!cached.contains("0.0%"));
        assert!(!cached.contains("0.00"));
        assert!(!cached.contains("GPU POWER"));

        let local = plain(&view(vec![sample(146.0, 0.0, 0.0, 0)], None, true), 120);
        assert!(local.contains("42 prompt · cold load 1.5s"), "{local}");
        assert!(local.contains("hash abcdef012345"), "{local}");
        assert!(local.contains("RSS 4096 MiB"), "{local}");
        assert!(local.contains("76.0 / 128.0 GiB"), "{local}");
        assert!(local.contains("52.0 GiB free"), "{local}");
        assert!(local.contains("local engine"), "{local}");

        let narrow = plain(
            &view(vec![sample(146.0, 0.0, 0.0, 0)], Some(1000), false),
            40,
        );
        assert!(narrow.lines().all(|line| line.chars().count() <= 60), "{narrow}");
    }

    #[test]
    fn multi_iter_detail_shows_the_best_decode_rate() {
        let text = plain(
            &view(
                vec![sample(100.0, 0.0, 0.0, 0), sample(150.0, 0.0, 0.0, 0)],
                None,
                false,
            ),
            80,
        );
        assert!(text.contains("best 150.0 tok/s across 2 iterations"), "{text}");
        assert!(text.contains("#2"));
    }

    #[test]
    fn color_escapes_do_not_change_the_visible_text() {
        let mut report = view(vec![sample(146.0, 4.74, 86.3, 10)], Some(36_800), true);
        report.emit_json = true;
        let colored = format_report_with(&report, &Ink::test(ThemeName::Dark), 80);
        let plain = format_report(&report, false, 80);
        // Accent and muted text painted on the dark background.
        assert!(colored.contains("\x1b[1;38;2;34;211;238;48;2;14;15;17mBARE"), "{colored:?}");
        assert!(colored.contains("38;2;157;165;175;48;2;14;15;17m"));
        assert_eq!(strip_ansi(&colored), plain);
        // The JSON line stays machine-readable: the terminal is reset before it.
        let json_line = colored.lines().find(|l| l.starts_with("BARE_BENCH_JSON ")).unwrap();
        assert!(!json_line.contains('\u{1b}'));
        assert!(colored.contains("\x1b[0m\nBARE_BENCH_JSON {"));
    }

    #[test]
    fn json_line_is_opt_in() {
        let mut report = view(vec![sample(146.0, 0.0, 0.0, 0)], None, false);
        report.emit_json = true;
        let text = format_report(&report, false, 80);
        assert!(text.contains("BARE / BENCH"));
        assert!(text.contains("BARE_BENCH_JSON {"));
        assert!(text.contains("\"decode_tok_s\":146.0"));
    }

    #[test]
    fn server_usage_wins_and_cached_prefixes_are_not_divided_by_ttft() {
        let server = iter_from_observation(&Observation {
            solospec: None,
            prompt_tokens: 42,
            cached_tokens: 10,
            completion_tokens: 128,
            server_ttft_ms: Some(75.0),
            server_decode_tok_s: Some(146.0),
            accept_rate_pct: Some(86.3),
            mean_k: Some(4.74),
            decode_gpu_joules: None,
            decode_gpu_watts: None,
            gpu_tok_per_j: None,
            gpu_energy_method: None,
            first_token_ms: Some(10.0),
            last_token_ms: Some(20.0),
            took_ms: 1000.0,
        });
        assert_eq!(server.decode_tok_s, 146.0);
        assert_eq!(server.ttft_ms, 75.0);
        assert!((server.prefill_tok_s - (32.0 / 0.075)).abs() < 1e-6);

        let fallback = iter_from_observation(&Observation {
            solospec: None,
            prompt_tokens: 8,
            cached_tokens: 0,
            completion_tokens: 5,
            server_ttft_ms: None,
            server_decode_tok_s: None,
            accept_rate_pct: None,
            mean_k: None,
            decode_gpu_joules: None,
            decode_gpu_watts: None,
            gpu_tok_per_j: None,
            gpu_energy_method: None,
            first_token_ms: Some(100.0),
            last_token_ms: Some(200.0),
            took_ms: 250.0,
        });
        assert_eq!(fallback.ttft_ms, 100.0);
        assert!((fallback.decode_tok_s - 40.0).abs() < 1e-9);
        assert!((fallback.prefill_tok_s - 80.0).abs() < 1e-9);

        let cached = iter_from_observation(&Observation {
            prompt_tokens: 40,
            cached_tokens: 40,
            completion_tokens: 4,
            server_ttft_ms: Some(10.0),
            server_decode_tok_s: Some(12.0),
            ..Observation::default()
        });
        assert_eq!(cached.prefill_tok_s, 0.0);
    }

    /// The 3-workload result table is intentionally wider than 80 columns; the tile that
    /// carries the energy label must not clip inside its column.
    fn assert_label_line_fits(text: &str, needle: &str, width: usize) {
        let line = text
            .lines()
            .find(|line| line.contains(needle))
            .unwrap_or_else(|| panic!("missing {needle:?} in:\n{text}"));
        assert!(
            line.chars().count() <= width,
            "energy label line exceeds {width} columns ({}): {line}",
            line.chars().count()
        );
    }

    fn integrated_suite(iterations: usize) -> BenchView {
        let opts = HttpBench {
            url: "http://127.0.0.1:8080".into(),
            api_key: None,
            model: None,
            prompt: None,
            ctx_sizes: Vec::new(),
            max_ctx: None,
            tokens: 256,
            warmup: 0,
            iters: iterations,
            reasoning_effort: None,
            json: false,
            json_out: None,
        };
        let energy = |joules, watts, eff| IterStat {
            solospec: None,
            prompt_tokens: 58,
            cached_tokens: 0,
            output_tokens: 256,
            decode_tok_s: 146.0,
            ttft_ms: 90.0,
            took_ms: 1670.0,
            prefill_tok_s: 644.4,
            accept_rate_pct: 0.0,
            mean_k: 0.0,
            decode_gpu_joules: Some(joules),
            decode_gpu_watts: Some(watts),
            gpu_tok_per_j: Some(eff),
            gpu_energy_method: Some("nvml_integrated".into()),
        };
        let prefill = vec![IterStat {
            solospec: None,
            prompt_tokens: 2088,
            cached_tokens: 0,
            output_tokens: 1,
            decode_tok_s: 0.0,
            ttft_ms: 1450.0,
            took_ms: 1460.0,
            prefill_tok_s: 1440.0,
            accept_rate_pct: 0.0,
            mean_k: 0.0,
            decode_gpu_joules: None,
            decode_gpu_watts: None,
            gpu_tok_per_j: None,
            gpu_energy_method: None,
        }];
        // Code: 255 decoded tokens / 64.3 J ≈ 3.97 tok/J. Prose: 255 / 114 ≈ 2.24 tok/J.
        // The two workloads deliberately carry different energy so cross-contamination shows.
        let code: Vec<IterStat> = (0..iterations).map(|_| energy(64.3, 36.8, 3.97)).collect();
        let prose: Vec<IterStat> = (0..iterations).map(|_| energy(114.0, 36.8, 2.24)).collect();
        let mut report = view_from_http_suite(
            &opts,
            "http://127.0.0.1:8080",
            "qwen4-live",
            prefill,
            code,
            prose,
            None,
            iterations,
            Provenance::new("qwen4-live".into(), "NVFP4".into(), false, Some(262_144)),
        );
        report.memory = Some(MemoryStats {
            used_bytes: 57 << 30,
            total_bytes: 121 << 30,
            available_bytes: 64 << 30,
        });
        // A stale, higher 1 Hz snapshot must NOT override the integrated decode watts.
        report.gpu_power_mw = Some(60_000);
        report
    }

    #[test]
    fn integrated_energy_is_per_workload_and_labelled_nvml_without_clipping() {
        let report = integrated_suite(2);
        for width in [80, 92] {
            let text = plain(&report, width);
            assert!(text.contains("GPU ENERGY"), "{text}");
            assert!(text.contains("3.97 GPU tok/J · NVML"), "{text}");
            assert!(text.contains("36.8 W"), "{text}");
            assert!(!text.contains("· snapshot"), "{text}");
            assert!(!text.contains("60.0 W"), "{text}");
            assert_label_line_fits(&text, "GPU tok/J · NVML", width);
        }
        let json = &report.json;
        assert_eq!(json["code_gpu_tok_per_j"], json!(3.97));
        assert_eq!(json["prose_gpu_tok_per_j"], json!(2.24));
        assert_eq!(json["gpu_tok_per_j"], json!(3.97));
        assert_eq!(json["code_decode_gpu_joules"], json!(128.6));
        assert_eq!(json["prose_decode_gpu_joules"], json!(228.0));
        assert_eq!(json["code_decode_gpu_watts"], json!(36.8));
        assert_eq!(json["gpu_power_source"], json!("NVML"));
        assert_eq!(json["gpu_power_scope"], json!("gpu_only"));
        assert_eq!(json["gpu_energy_method"], json!("time_integrated"));
    }

    #[test]
    fn integrated_usage_fields_are_parsed_and_bad_values_are_rejected() {
        let usage = json!({
            "decode_gpu_joules": 64.3,
            "decode_gpu_watts": 36.8,
            "gpu_tok_per_j": 3.97,
            "gpu_energy_method": "nvml_trapezoidal",
        });
        let mut observation = Observation::default();
        apply_usage(&usage, &mut observation);
        let stat = iter_from_observation(&observation);
        assert_eq!(stat.decode_gpu_joules, Some(64.3));
        assert_eq!(stat.decode_gpu_watts, Some(36.8));
        assert_eq!(stat.gpu_tok_per_j, Some(3.97));
        assert_eq!(stat.gpu_energy_method.as_deref(), Some("nvml_trapezoidal"));

        let mut bad = Observation::default();
        apply_usage(
            &json!({
                "decode_gpu_joules": -1.0,
                "decode_gpu_watts": f64::NAN,
                "gpu_tok_per_j": 0.0,
            }),
            &mut bad,
        );
        assert!(bad.decode_gpu_joules.is_none());
        assert!(bad.decode_gpu_watts.is_none());
        assert!(bad.gpu_tok_per_j.is_none());
        assert!(!runs_have_integrated(&[iter_from_observation(&bad)]));
    }

    #[test]
    fn snapshot_only_suite_is_labelled_snapshot() {
        let opts = HttpBench {
            url: "http://127.0.0.1:8080".into(),
            api_key: None,
            model: None,
            prompt: None,
            ctx_sizes: Vec::new(),
            max_ctx: None,
            tokens: 256,
            warmup: 0,
            iters: 1,
            reasoning_effort: None,
            json: false,
            json_out: None,
        };
        let run = IterStat {
            solospec: None,
            prompt_tokens: 58,
            cached_tokens: 0,
            output_tokens: 256,
            decode_tok_s: 146.0,
            ttft_ms: 90.0,
            took_ms: 1670.0,
            prefill_tok_s: 644.4,
            accept_rate_pct: 0.0,
            mean_k: 0.0,
            decode_gpu_joules: None,
            decode_gpu_watts: None,
            gpu_tok_per_j: None,
            gpu_energy_method: None,
        };
        let mut report = view_from_http_suite(
            &opts,
            "http://127.0.0.1:8080",
            "old-server",
            vec![run.clone()],
            vec![run.clone()],
            vec![run],
            None,
            1,
            Provenance::new("old-server".into(), "NVFP4".into(), false, None),
        );
        report.memory = Some(MemoryStats {
            used_bytes: 57 << 30,
            total_bytes: 121 << 30,
            available_bytes: 64 << 30,
        });
        report.gpu_power_mw = Some(36_800);
        let text = plain(&report, 80);
        assert!(text.contains("GPU tok/J · snapshot"), "{text}");
        assert!(!text.contains("· NVML"), "{text}");
        assert_label_line_fits(&text, "GPU tok/J · snapshot", 80);
    }

    fn strip_ansi(text: &str) -> String {
        let mut out = String::new();
        let mut chars = text.chars().peekable();
        while let Some(ch) = chars.next() {
            if ch == '\u{1b}' && chars.peek() == Some(&'[') {
                chars.next();
                for next in chars.by_ref() {
                    if next.is_ascii_alphabetic() {
                        break;
                    }
                }
            } else {
                out.push(ch);
            }
        }
        out
    }

    fn spawn_bench_mock(model_id: &str, extra_ids: &[&str], decode_tok_s: f64) -> (String, u16) {
        use std::io::Write;
        use std::net::TcpListener;
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let port = addr.port();
        listener.set_nonblocking(true).unwrap();
        let model = model_id.to_owned();
        let mut ids = vec![model.clone()];
        ids.extend(extra_ids.iter().map(|s| (*s).to_owned()));
        std::thread::spawn(move || {
            let started = Instant::now();
            let mut idle = Instant::now();
            let mut seen = false;
            loop {
                match listener.accept() {
                    Ok((mut stream, _)) => {
                        seen = true;
                        idle = Instant::now();
                        stream.set_nonblocking(false).ok();
                        stream.set_read_timeout(Some(Duration::from_secs(2))).ok();
                        let mut buf = Vec::new();
                        let mut tmp = [0u8; 2048];
                        loop {
                            match stream.read(&mut tmp) {
                                Ok(0) | Err(_) => break,
                                Ok(n) => {
                                    buf.extend_from_slice(&tmp[..n]);
                                    if let Some(pos) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
                                        let headers = String::from_utf8_lossy(&buf[..pos + 4]);
                                        let cl = headers
                                            .lines()
                                            .find_map(|l| {
                                                let (k, v) = l.split_once(':')?;
                                                k.eq_ignore_ascii_case("content-length")
                                                    .then(|| v.trim().parse::<usize>().ok())
                                                    .flatten()
                                            })
                                            .unwrap_or(0);
                                        if buf.len() >= pos + 4 + cl {
                                            break;
                                        }
                                    }
                                }
                            }
                        }
                        let req = String::from_utf8_lossy(&buf);
                        let first = req.lines().next().unwrap_or("");
                        let (ctype, body) = if first.starts_with("GET /v1/models ") {
                            let data: Vec<Value> = ids
                                .iter()
                                .map(|id| json!({"id": id, "object": "model"}))
                                .collect();
                            ("application/json", json!({"object": "list", "data": data}).to_string())
                        } else if first.starts_with("GET /telemetry/v1 ") {
                            (
                                "application/json",
                                json!({
                                    "instance_id": format!("mock-{port}"),
                                    "sample_ms": 1,
                                    "model": model,
                                    "output_tokens_total": 100,
                                    "active_requests": 0,
                                    "queued_requests": 0,
                                    "recent_requests": []
                                })
                                .to_string(),
                            )
                        } else if first.starts_with("POST /v1/chat/completions ") {
                            let sse = format!(
                                "data: {{\"choices\":[{{\"delta\":{{\"content\":\"hi\"}}}}]}}\n\n\
                                 data: {{\"choices\":[],\"usage\":{{\"prompt_tokens\":10,\"completion_tokens\":8,\"prompt_tokens_details\":{{\"cached_tokens\":0}},\"ttft_ms\":50,\"decode_tok_s\":{decode_tok_s},\"accept_rate_pct\":0,\"mean_k\":0}}}}\n\n\
                                 data: [DONE]\n\n"
                            );
                            ("text/event-stream", sse)
                        } else {
                            let msg = r#"{"error":{"message":"not found"}}"#;
                            let resp = format!(
                                "HTTP/1.1 404 Not Found\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{msg}",
                                msg.len()
                            );
                            let _ = stream.write_all(resp.as_bytes());
                            continue;
                        };
                        let resp = format!(
                            "HTTP/1.1 200 OK\r\nContent-Type: {ctype}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                            body.len()
                        );
                        let _ = stream.write_all(resp.as_bytes());
                    }
                    Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                        if (seen && idle.elapsed() > Duration::from_secs(5))
                            || started.elapsed() > Duration::from_secs(20)
                        {
                            break;
                        }
                        std::thread::sleep(Duration::from_millis(5));
                    }
                    Err(_) => break,
                }
            }
        });
        (format!("http://{addr}"), port)
    }

    #[test]
    fn resolves_and_routes_local_http_targets() {
        let fallback = resolve_http_targets_from(&[], None, None).unwrap();
        assert_eq!(fallback.len(), 1);
        assert_eq!(fallback[0].url, DEFAULT_URL);

        let (qwen_url, qwen_port) = spawn_bench_mock("/home/u/Qwen4-35B-A3B", &["hermes"], 142.0);
        let (muse_url, muse_port) = spawn_bench_mock("/home/u/Muse-Glimmer-1.5-30B-NVFP4", &[], 88.5);
        let discovered = vec![
            MonitorTarget {
                url: qwen_url.clone(),
                authority: format!("127.0.0.1:{qwen_port}"),
                port: qwen_port,
                model: Some("Qwen4-35B-A3B".into()),
            },
            MonitorTarget {
                url: muse_url.clone(),
                authority: format!("127.0.0.1:{muse_port}"),
                port: muse_port,
                model: Some("Muse-Glimmer-1.5-30B-NVFP4".into()),
            },
        ];

        let all = resolve_http_targets_from(&discovered, None, None).unwrap();
        assert_eq!(all.len(), 2);
        assert_eq!(all[0].url, qwen_url);
        assert_eq!(all[1].url, muse_url);

        let muse_only = resolve_http_targets_from(&discovered, None, Some("muse".into())).unwrap();
        assert_eq!(muse_only.len(), 1);
        assert_eq!(muse_only[0].url, muse_url);
        assert_eq!(muse_only[0].model.as_deref(), Some("/home/u/Muse-Glimmer-1.5-30B-NVFP4"));

        let lora = resolve_http_targets_from(&discovered, None, Some("hermes".into())).unwrap();
        assert_eq!(lora.len(), 1);
        assert_eq!(lora[0].url, qwen_url);
        assert_eq!(lora[0].model.as_deref(), Some("hermes"));

        let err = resolve_http_targets_from(&discovered, None, Some("nonexistent".into())).unwrap_err();
        assert!(err.contains("nonexistent"), "{err}");
        assert!(err.contains("Qwen4-35B-A3B") && err.contains(&qwen_url), "{err}");
        assert!(err.contains("Muse-Glimmer-1.5-30B-NVFP4") && err.contains(&muse_url), "{err}");
    }

    #[test]
    fn benchmarks_multiple_servers_sequentially_and_handles_json_modes() {
        let (qwen_url, qwen_port) = spawn_bench_mock("/home/u/Qwen4-35B-A3B", &[], 142.0);
        let (muse_url, muse_port) = spawn_bench_mock("/home/u/Muse-Glimmer-1.5-30B-NVFP4", &[], 88.5);
        let targets = vec![
            HttpTarget {
                url: qwen_url.clone(),
                model: None,
                label: Some(format!("Qwen4-35B-A3B ({qwen_port})")),
            },
            HttpTarget {
                url: muse_url.clone(),
                model: None,
                label: Some(format!("Muse-Glimmer-1.5-30B-NVFP4 ({muse_port})")),
            },
        ];
        let base_opts = HttpBench {
            url: qwen_url.clone(),
            api_key: None,
            model: None,
            prompt: Some("Say hi.".into()),
            ctx_sizes: Vec::new(),
            max_ctx: None,
            tokens: 8,
            warmup: 0,
            iters: 1,
            reasoning_effort: None,
            json: true,
            json_out: None,
        };

        let views = benchmark_http_targets(&base_opts, &targets).unwrap();
        assert_eq!(views.len(), 2);
        let rendered = format_reports(&views, false, 92);
        assert!(rendered.contains("Qwen4-35B-A3B"), "{rendered}");
        assert!(rendered.contains("Muse-Glimmer-1.5-30B-NVFP4"), "{rendered}");
        assert!(rendered.contains(&qwen_url) && rendered.contains(&muse_url), "{rendered}");
        assert!(rendered.contains("142.0 tok/s") && rendered.contains("88.5 tok/s"), "{rendered}");
        let json_lines: Vec<Value> = rendered
            .lines()
            .filter_map(|l| l.strip_prefix("BARE_BENCH_JSON "))
            .map(|l| serde_json::from_str(l).unwrap())
            .collect();
        assert_eq!(json_lines.len(), 2);
        assert_eq!(json_lines[0]["endpoint"], json!(qwen_url));
        assert_eq!(json_lines[1]["endpoint"], json!(muse_url));

        let multi_path = std::env::temp_dir().join(format!(
            "bare-bench-multi-{}-{}.json",
            std::process::id(),
            next_nonce()
        ));
        let mut multi_file_opts = base_opts.clone();
        multi_file_opts.json_out = Some(multi_path.display().to_string());
        let file_views = benchmark_http_targets(&multi_file_opts, &targets).unwrap();
        let file_rendered = format_reports(&file_views, false, 92);
        assert!(!file_rendered.contains("BARE_BENCH_JSON"), "{file_rendered}");
        let multi_json: Value = serde_json::from_str(&std::fs::read_to_string(&multi_path).unwrap()).unwrap();
        assert_eq!(multi_json["servers"].as_array().unwrap().len(), 2);
        assert_eq!(multi_json["servers"][0]["endpoint"], json!(qwen_url));
        assert_eq!(multi_json["servers"][1]["endpoint"], json!(muse_url));
        std::fs::remove_file(&multi_path).ok();

        let single_path = std::env::temp_dir().join(format!(
            "bare-bench-single-{}-{}.json",
            std::process::id(),
            next_nonce()
        ));
        let mut single_file_opts = base_opts;
        single_file_opts.json_out = Some(single_path.display().to_string());
        let single_views = benchmark_http_targets(&single_file_opts, &targets[..1]).unwrap();
        assert_eq!(single_views.len(), 1);
        let single_json: Value = serde_json::from_str(&std::fs::read_to_string(&single_path).unwrap()).unwrap();
        assert!(single_json.get("servers").is_none());
        assert_eq!(single_json["endpoint"], json!(qwen_url));
        std::fs::remove_file(&single_path).ok();
    }
}
