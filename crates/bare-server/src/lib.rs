use std::cell::RefCell;
use std::collections::HashMap;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{IpAddr, TcpListener, TcpStream};
use std::num::NonZeroUsize;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{mpsc, Arc, Mutex};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use serde::Deserialize;
use serde_json::{json, Value};

mod anthropic;
pub mod checkpoints;
pub mod metrics;
pub mod monitor;
mod power;
#[cfg(target_os = "linux")]
pub use power::GpuPowerReader;
mod refusal_guard;
mod responses;
// Share the runtime affinity implementation without changing workspace dependencies.
#[path = "../../bare-runtime/src/affinity.rs"]
mod affinity;
pub mod scheduler;
pub mod xray;

use scheduler::{QueueSlot, RequestQueue, ResponseEvents, ServerChunk};

pub use metrics::{MetricsBackend, RequestTimings, ServerMetrics, VmmMetricsSnapshot};
pub use scheduler::{BatchInferenceBackend, BatchRequest};

/// Default cap on an HTTP request body: large enough for base64 multimodal requests.
pub const DEFAULT_MAX_BODY_BYTES: usize = 64 * 1024 * 1024;
pub const DEFAULT_MAX_CONNECTIONS: usize = 256;
pub const DEFAULT_MAX_CONNECTIONS_PER_IP: usize = 32;
const MAX_REJECTION_DRAINS: usize = 64;
/// Pause after a failed `accept`.
const ACCEPT_BACKOFF: Duration = Duration::from_millis(50);
/// Longest accepted request line (method, target, version).
pub const MAX_REQUEST_LINE_BYTES: usize = 8 * 1024;
/// Most header lines accepted in one request.
pub const MAX_HEADER_COUNT: usize = 64;
/// Most header bytes (all header lines together) accepted in one request.
pub const MAX_HEADER_BYTES: usize = 64 * 1024;

#[derive(Debug, Clone)]
pub struct ServeConfig {
    /// Optional one-shot notification after binding and starting the scheduler.
    pub on_listening: Option<mpsc::Sender<monitor::LiveMonitor>>,
    pub api_key: Option<String>,
    pub max_queue: usize,
    /// At most this many connections can hold a handler thread.
    pub max_connections: usize,
    /// At most this many handler threads per non-loopback peer IP.
    pub max_connections_per_ip: usize,
    /// Time allowed for the first request byte, within the overall header deadline.
    pub first_byte_timeout: Duration,
    /// Extra time allowed for a body, in addition to its transfer budget.
    pub body_grace: Duration,
    /// Minimum average body transfer rate in bytes per second.
    pub body_min_bytes_per_sec: NonZeroUsize,
    /// Total time allowed to receive the request line and headers.
    pub header_timeout: Duration,
    /// Reuse HTTP/1.1 connections that do not send `Connection: close`. Error and
    /// streaming (SSE) responses still close the connection.
    pub keep_alive: bool,
    /// Longest a kept-alive connection waits for the next request's first byte.
    pub keep_alive_timeout: Duration,
    /// Hard cap on requests served over one connection, kept-alive or not.
    pub max_requests_per_connection: usize,
    /// Requests whose `Content-Length` or decoded chunked body exceeds this are answered `413`.
    pub max_body_bytes: usize,
    /// `Access-Control-Allow-Origin` value; `None` sends no CORS headers and answers
    /// `OPTIONS` with `405`.
    pub cors_origin: Option<String>,
    /// `X-Bare-Execution` value sent on every response (execution mode, dense-weight
    /// precision, reordered ops); `None` sends no such header.
    pub execution: Option<String>,
    /// Operator sampling defaults applied only where a request omits the field.
    pub sampling_defaults: SamplingDefaults,
}

/// Server-side sampling defaults (`bare serve --default-*`). Each `Some` field
/// replaces the built-in default for requests that omit that field; explicit
/// client values always win.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct SamplingDefaults {
    pub temperature: Option<f32>,
    pub top_p: Option<f32>,
    /// `0` disables top-k.
    pub top_k: Option<usize>,
    pub min_p: Option<f32>,
    pub presence_penalty: Option<f32>,
    pub repetition_penalty: Option<f32>,
}

impl SamplingDefaults {
    /// Checks every configured field against the OpenAI request ranges.
    pub fn validate(&self) -> Result<(), String> {
        fn check(name: &str, value: Option<f32>, ok: impl Fn(f32) -> bool, range: &str) -> Result<(), String> {
            match value {
                Some(v) if !v.is_finite() || !ok(v) => {
                    Err(format!("default {name} must be a finite number in {range}, got {v}"))
                }
                _ => Ok(()),
            }
        }
        check("temperature", self.temperature, |v| (0.0..=2.0).contains(&v), "0.0..=2.0")?;
        check("top_p", self.top_p, |v| (0.0..=1.0).contains(&v), "0.0..=1.0")?;
        check("min_p", self.min_p, |v| (0.0..=1.0).contains(&v), "0.0..=1.0")?;
        check("presence_penalty", self.presence_penalty, |v| (-2.0..=2.0).contains(&v), "-2.0..=2.0")?;
        check("repetition_penalty", self.repetition_penalty, |v| v > 0.0 && v <= 4.0, "(0.0, 4.0]")
    }

    /// True when no default is configured (built-in sampling behavior).
    pub fn is_empty(&self) -> bool {
        *self == Self::default()
    }

    /// The configured fields only, as advertised on `GET /v1/models`.
    pub fn to_json(&self) -> Value {
        let mut map = serde_json::Map::new();
        if let Some(t) = self.temperature {
            map.insert("temperature".into(), json!(t));
        }
        if let Some(p) = self.top_p {
            map.insert("top_p".into(), json!(p));
        }
        if let Some(k) = self.top_k {
            map.insert("top_k".into(), json!(k));
        }
        if let Some(p) = self.min_p {
            map.insert("min_p".into(), json!(p));
        }
        if let Some(p) = self.presence_penalty {
            map.insert("presence_penalty".into(), json!(p));
        }
        if let Some(r) = self.repetition_penalty {
            map.insert("repetition_penalty".into(), json!(r));
        }
        Value::Object(map)
    }
}

/// Resolved OpenAI sampling: explicit request values, then server defaults,
/// then the built-in `0.0 / 1.0 / 0 / 0.0 / 1.0`.
#[derive(Debug, Clone, Copy, PartialEq)]
struct ResolvedSampling {
    temperature: f32,
    top_p: f32,
    top_k: usize,
    min_p: f32,
    presence_penalty: f32,
    repetition_penalty: f32,
}

/// Validates the explicit OpenAI sampling fields and resolves omitted ones
/// against `defaults`. `top_k` `-1` or `0` explicitly disables top-k, overriding
/// any server default.
fn resolve_openai_sampling(
    defaults: &SamplingDefaults,
    temperature: Option<f32>,
    top_p: Option<f32>,
    top_k: Option<i64>,
    min_p: Option<f32>,
    presence_penalty: Option<f32>,
    repetition_penalty: Option<f32>,
) -> Result<ResolvedSampling, String> {
    validate_sampling(temperature, top_p, min_p)?;
    let top_k = validate_penalties(top_k, presence_penalty, repetition_penalty)?;
    Ok(ResolvedSampling {
        temperature: temperature.or(defaults.temperature).unwrap_or(0.0),
        top_p: top_p.or(defaults.top_p).unwrap_or(1.0),
        top_k: top_k.or(defaults.top_k).unwrap_or(0),
        min_p: min_p.or(defaults.min_p).unwrap_or(0.0),
        presence_penalty: presence_penalty.or(defaults.presence_penalty).unwrap_or(0.0),
        repetition_penalty: repetition_penalty.or(defaults.repetition_penalty).unwrap_or(1.0),
    })
}

impl Default for ServeConfig {
    fn default() -> Self {
        Self {
            on_listening: None,
            api_key: None,
            max_queue: 32,
            max_connections: DEFAULT_MAX_CONNECTIONS,
            max_connections_per_ip: DEFAULT_MAX_CONNECTIONS_PER_IP,
            first_byte_timeout: Duration::from_secs(5),
            body_grace: Duration::from_secs(10),
            body_min_bytes_per_sec: NonZeroUsize::new(256 * 1024).unwrap(),
            header_timeout: Duration::from_secs(30),
            keep_alive: true,
            keep_alive_timeout: Duration::from_secs(1),
            max_requests_per_connection: 128,
            max_body_bytes: DEFAULT_MAX_BODY_BYTES,
            cors_origin: None,
            execution: None,
            sampling_defaults: SamplingDefaults::default(),
        }
    }
}

impl ServeConfig {
    fn body_timeout(&self, content_len: usize) -> Duration {
        let rate = self.body_min_bytes_per_sec.get() as u128;
        let nanos = content_len as u128 * 1_000_000_000 / rate;
        let transfer = Duration::new((nanos / 1_000_000_000) as u64, (nanos % 1_000_000_000) as u32);
        self.body_grace.saturating_add(transfer)
    }
}

/// Whether `host` (a `--host` value) only accepts connections from this machine.
pub fn is_loopback_host(host: &str) -> bool {
    let host = host.trim_start_matches('[').trim_end_matches(']');
    host.eq_ignore_ascii_case("localhost")
        || host
            .parse::<std::net::IpAddr>()
            .is_ok_and(|ip| ip.is_loopback())
}

/// `host:port` for `TcpListener::bind`, bracketing bare IPv6 literals.
pub fn bind_address(host: &str, port: u16) -> String {
    if host.contains(':') && !host.starts_with('[') {
        format!("[{host}]:{port}")
    } else {
        format!("{host}:{port}")
    }
}

/// The startup warning for a network-reachable server without an API key, if one applies.
pub fn network_auth_warning(host: &str, port: u16, config: &ServeConfig) -> Option<String> {
    (!is_loopback_host(host) && config.api_key.is_none()).then(|| {
        format!(
            "WARNING: bare serve is listening on {} without --api-key or BARE_API_KEY; endpoint is unauthenticated on the network.",
            bind_address(host, port)
        )
    })
}

#[derive(Debug, Clone, Default, PartialEq)]
pub enum ResponseFormat {
    #[default]
    Text,
    JsonObject,
    JsonSchema(Value),
}

impl ResponseFormat {
    pub fn is_structured(&self) -> bool {
        !matches!(self, Self::Text)
    }

    fn parse(value: Value) -> Result<Self, String> {
        let object = value
            .as_object()
            .ok_or("response_format must be an object")?;
        let ty = value["type"]
            .as_str()
            .ok_or("response_format.type must be a string")?;
        let extra = object
            .keys()
            .any(|key| key != "type" && !(ty == "json_schema" && key == "json_schema"));
        if extra {
            return Err("unexpected response_format field".into());
        }
        match ty {
            "text" => Ok(Self::Text),
            "json_object" => Ok(Self::JsonObject),
            "json_schema" => {
                let spec = value["json_schema"]
                    .as_object()
                    .ok_or("response_format.json_schema must be an object")?;
                if spec
                    .keys()
                    .any(|k| !matches!(k.as_str(), "name" | "description" | "schema" | "strict"))
                {
                    return Err("unexpected response_format.json_schema field".into());
                }
                let name = spec
                    .get("name")
                    .and_then(Value::as_str)
                    .ok_or("json_schema.name must be a string")?;
                if name.is_empty()
                    || name.len() > 64
                    || !name
                        .bytes()
                        .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
                {
                    return Err("json_schema.name must be 1–64 ASCII letters, digits, underscores or hyphens".into());
                }
                if spec.get("strict").is_some_and(|v| !v.is_boolean())
                    || spec.get("description").is_some_and(|v| !v.is_string())
                {
                    return Err(
                        "json_schema.strict must be boolean and description must be a string"
                            .into(),
                    );
                }
                let schema = spec
                    .get("schema")
                    .filter(|v| v.is_object())
                    .ok_or("json_schema.schema must be an object")?;
                Ok(Self::JsonSchema(schema.clone()))
            }
            _ => Err(format!("unsupported response_format.type {ty:?}")),
        }
    }
}

impl<'de> Deserialize<'de> for ResponseFormat {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        Self::parse(Value::deserialize(deserializer)?).map_err(serde::de::Error::custom)
    }
}

/// Error prefix recognized by HTTP handlers to emit `404 Not Found` (`model_not_found`).
pub const MODEL_NOT_FOUND_PREFIX: &str = "model_not_found:";

/// Entry advertised by `GET /v1/models` (base checkpoint or a loaded LoRA adapter).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ServedModelInfo {
    pub id: String,
    pub root: Option<String>,
    pub parent: Option<String>,
}

/// Resolves a request's `"model"` against a served-model catalog (`listed[0]` = base).
///
/// A missing or blank name selects the base model. A name equal to a listed `id` (or its
/// `root` directory) selects that entry. A single-model server accepts any other name as
/// the base model, as in v0.5 (clients often send their own model names); a multi-model
/// server rejects it with a `MODEL_NOT_FOUND_PREFIX` error (HTTP 404).
pub fn resolve_from_catalog(
    listed: &[ServedModelInfo],
    model_id: &str,
    requested: Option<&str>,
) -> Result<String, String> {
    let Some(name) = requested.map(str::trim).filter(|s| !s.is_empty()) else {
        return Ok(model_id.to_owned());
    };
    if name == model_id {
        return Ok(model_id.to_owned());
    }
    if listed.len() > 1 {
        let base_tag = format!("{model_id}:base");
        if (name == "base" || name == base_tag) && listed.iter().any(|m| m.id == model_id) {
            return Ok(model_id.to_owned());
        }
        if let Some(sub) = name.strip_prefix(&format!("{model_id}:")) {
            if listed.iter().any(|m| m.id == sub && m.parent.is_some()) {
                return Ok(name.to_owned());
            }
        }
    }
    if let Some(entry) = listed
        .iter()
        .find(|m| m.id == name)
        .or_else(|| listed.iter().find(|m| m.root.as_deref() == Some(name)))
    {
        return Ok(entry.id.clone());
    }
    if listed.len() <= 1 {
        return Ok(model_id.to_owned());
    }
    let available: Vec<&str> = listed.iter().map(|m| m.id.as_str()).collect();
    Err(format!(
        "{MODEL_NOT_FOUND_PREFIX} the model {name:?} does not exist (available: {})",
        available.join(", ")
    ))
}

/// True for errors that map to HTTP 404 `model_not_found`.
pub(crate) fn is_model_not_found(error: &str) -> bool {
    error.starts_with(MODEL_NOT_FOUND_PREFIX)
}

/// Client-facing text of a `model_not_found` error (without the routing prefix).
pub(crate) fn model_not_found_message(error: &str) -> &str {
    error.strip_prefix(MODEL_NOT_FOUND_PREFIX).unwrap_or(error).trim()
}

/// Served-model catalog captured before the backend moves onto the scheduler thread, so
/// connection threads can list models and reject unknown names before any response
/// header (including `200 OK` SSE headers) is written. The worker re-resolves every job
/// with the backend's own `resolve_requested_model`, which stays authoritative.
#[derive(Debug, Clone)]
pub(crate) struct ModelCatalog {
    model_id: Arc<str>,
    listed: Arc<[ServedModelInfo]>,
}

impl ModelCatalog {
    pub(crate) fn new(model_id: &str, mut listed: Vec<ServedModelInfo>) -> Self {
        if listed.is_empty() {
            listed.push(ServedModelInfo { id: model_id.to_owned(), root: None, parent: None });
        }
        Self { model_id: Arc::from(model_id), listed: Arc::from(listed) }
    }

    pub(crate) fn resolve(&self, requested: Option<&str>) -> Result<String, String> {
        resolve_from_catalog(&self.listed, &self.model_id, requested)
    }

    /// OpenAI `GET /v1/models` body; `root` / `parent` only appear when set.
    pub(crate) fn models_json(&self) -> Value {
        let data: Vec<Value> = self
            .listed
            .iter()
            .map(|m| {
                let mut entry = json!({"id": m.id, "object": "model", "owned_by": "bare"});
                if let Some(root) = &m.root {
                    entry["root"] = json!(root);
                }
                if let Some(parent) = &m.parent {
                    entry["parent"] = json!(parent);
                }
                entry
            })
            .collect();
        json!({"object": "list", "data": data})
    }
}

#[derive(Debug, Clone)]
pub struct GenerateParams {
    pub requested_model: Option<String>,
    pub prompt: String,
    /// An exact, already-tokenized prompt; never round-trip token-ID input through text.
    pub prompt_ids: Option<Vec<u32>>,
    /// Unknown wire options, so a backend can reject unsupported inference modes.
    pub unsupported_options: Vec<String>,
    pub messages: Vec<Value>,
    pub tools: Option<Vec<Value>>,
    pub tool_choice: Option<Value>,
    pub is_chat: bool,
    pub max_tokens: usize,
    pub temperature: f32,
    pub top_p: f32,
    /// Keep only the `top_k` most likely tokens; `0` disables it.
    pub top_k: usize,
    /// Drop tokens whose probability is below `min_p` times the top token's; `0.0` disables it.
    pub min_p: f32,
    /// Subtracted from logits of tokens already generated, in `-2.0..=2.0`.
    pub presence_penalty: f32,
    /// HF-style repetition penalty over prompt and output tokens, in `(0.0, 4.0]`; `1.0` is off.
    pub repetition_penalty: f32,
    pub seed: Option<u64>,
    pub stop: Vec<String>,
    pub reasoning_effort: f32,
    pub image_urls: Vec<String>,
    pub response_format: ResponseFormat,
    pub refusal_guard: bool,
    pub choice_index: usize,
    pub choice_count: usize,
    pub retain_prompt: bool,
}

impl Default for GenerateParams {
    fn default() -> Self {
        Self {
            requested_model: None,
            prompt: String::new(),
            prompt_ids: None,
            unsupported_options: Vec::new(),
            messages: Vec::new(),
            tools: None,
            tool_choice: None,
            is_chat: false,
            max_tokens: 0,
            temperature: 0.0,
            top_p: 0.0,
            top_k: 0,
            min_p: 0.0,
            presence_penalty: 0.0,
            repetition_penalty: 1.0,
            seed: None,
            stop: Vec::new(),
            reasoning_effort: 0.0,
            image_urls: Vec::new(),
            response_format: ResponseFormat::default(),
            refusal_guard: false,
            choice_index: 0,
            choice_count: 0,
            retain_prompt: false,
        }
    }
}

impl GenerateParams {
    /// Map the request's legacy sampling effort to Qwen4's discrete levels.
    pub fn qwen4_reasoning_effort(&self) -> &'static str {
        match self.reasoning_effort {
            effort if effort <= 0.0 => "off",
            effort if effort <= 0.2 => "low",
            // Anthropic's largest budget tier has the legacy sampling value 0.8.
            effort if effort == 0.8 || effort >= 0.95 => "xhigh",
            _ => "high",
        }
    }

    /// Map the numeric `reasoning_effort` onto the effort names NemoChonk expects.
    pub fn nemochonk_reasoning_effort(&self) -> &'static str {
        if self.reasoning_effort <= 0.0 {
            "none"
        } else if self.reasoning_effort <= 0.35 {
            "low"
        } else if self.reasoning_effort <= 0.92 {
            // Includes the named level "high", which is 0.9.
            "high"
        } else {
            "max"
        }
    }
}

pub const QWEN4_EOS_TOKEN_IDS: [u32; 2] = [248046, 248044];

/// Combine model EOS IDs with other token stops, preserving first occurrence.
pub fn merge_stop_token_ids(eos: &[u32], stops: &[u32]) -> Vec<u32> {
    let mut merged = Vec::with_capacity(eos.len() + stops.len());
    for &id in eos.iter().chain(stops) {
        if !merged.contains(&id) {
            merged.push(id);
        }
    }
    merged
}

pub type RequestValidator = Arc<dyn Fn(&mut GenerateParams) -> Result<(), String> + Send + Sync>;

fn text_prompt_validator() -> RequestValidator {
    Arc::new(|params| {
        if params.prompt_ids.is_some() {
            Err("token-ID completion prompts are unavailable on this backend".into())
        } else {
            Ok(())
        }
    })
}

#[derive(Debug, Clone)]
pub enum StreamEvent {
    /// Prompt accounting, sent before generated content when known.
    Start { prompt_tokens: usize, cached_tokens: usize },
    /// Generated token count before detokenization. This event stays in the server.
    OutputTokens(usize),
    /// Newly computed prompt tokens; restored prefixes do not count.
    PrefillTokens(usize),
    /// The primary chain that a drafter proposed. This event stays in the server.
    XrayDraft {
        round: u64,
        source: xray::TokenSource,
        tokens: Vec<String>,
    },
    /// The tokens that one target pass produced, and where each came from. Sent next to the
    /// text events that carry the same tokens to the client. This event stays in the server.
    XrayRound {
        round: u64,
        tokens: Vec<xray::XrayToken>,
        proposed: usize,
        rejected_text: Option<String>,
        round_ms: Option<f64>,
    },
    /// Cumulative generated tokens inside the reasoning block, sent before the
    /// reasoning text they decode to whenever the count advances. OpenAI chat
    /// streams carry it as `delta.reasoning_tokens` on the next delta.
    ReasoningTokens(usize),
    Reasoning(String),
    Content(String),
    ToolCall {
        index: usize,
        id: String,
        name: String,
        arguments: String,
    },
}

/// LiteTree counts include sibling alternatives, not just a linear draft.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct SoloSpecStats {
    pub proposed: usize,
    pub accepted: usize,
    pub trees: usize,
    /// Sampling bypassed the loaded drafter. A short greedy turn can also have zero trees.
    pub sampled: bool,
}

impl SoloSpecStats {
    /// Sum choices or measured iterations using the same sampling settings.
    pub fn combine(self, other: Self) -> Self {
        Self {
            proposed: self.proposed.saturating_add(other.proposed),
            accepted: self.accepted.saturating_add(other.accepted),
            trees: self.trees.saturating_add(other.trees),
            sampled: self.sampled && other.sampled,
        }
    }
}

#[derive(Debug, Clone, Default)]
pub struct GenerateStats {
    pub solospec: Option<SoloSpecStats>,
    pub prompt_tokens: usize,
    pub cached_tokens: usize,
    pub ssd_spilled: bool,
    pub ssd_restored: bool,
    pub completion_tokens: usize,
    pub finish_reason: String,
    /// Matched user delimiter, if reported by the backend. OpenAI still sees "stop".
    pub stop_sequence: Option<String>,
    /// Request start to first streamed token (ms), when the backend measures it.
    pub ttft_ms: Option<f64>,
    pub decode_tok_s: Option<f64>,
    /// DSpark draft acceptance (%), speculative backends only.
    pub accept_rate_pct: Option<f64>,
    /// Mean speculative draft length K, speculative backends only.
    pub mean_k: Option<f64>,
    /// Mean accepted draft tokens per speculative round. Unlike `accept_rate_pct`, it does
    /// not fall as a draft tree gets wider. Speculative backends only.
    pub accepted_per_round: Option<f64>,
    /// Whether a cached KV prefix was reused, when the backend has a prefix cache.
    pub prefix_cache_hit: Option<bool>,
    /// Exact generated tokens spent reasoning, when the backend can attribute
    /// tokens to its thinking block; reported as
    /// `usage.completion_tokens_details.reasoning_tokens`.
    pub reasoning_tokens: Option<usize>,
}

/// Ordered, normalized JSON for template-sensitive backends. The existing
/// GenerateParams values remain available to backends that use ordinary JSON.
#[derive(Debug, Clone)]
pub struct WireChat {
    pub messages_json: String,
    pub tools_json: Option<String>,
}

#[derive(Clone, Deserialize)]
#[serde(untagged)]
enum WireJson {
    #[serde(deserialize_with = "wire_object")]
    Object(Vec<(String, Self)>),
    Array(Vec<Self>),
    Scalar(Value),
}

fn wire_object<'de, D: serde::Deserializer<'de>>(
    deserializer: D,
) -> Result<Vec<(String, WireJson)>, D::Error> {
    struct Object;
    impl<'de> serde::de::Visitor<'de> for Object {
        type Value = Vec<(String, WireJson)>;

        fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.write_str("a JSON object")
        }

        fn visit_map<A: serde::de::MapAccess<'de>>(
            self,
            mut map: A,
        ) -> Result<Self::Value, A::Error> {
            let mut fields: Self::Value = Vec::new();
            while let Some((name, value)) = map.next_entry()? {
                if let Some((_, old)) = fields.iter_mut().find(|(key, _)| *key == name) {
                    *old = value;
                } else {
                    fields.push((name, value));
                }
            }
            Ok(fields)
        }
    }
    deserializer.deserialize_map(Object)
}

impl serde::Serialize for WireJson {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        use serde::ser::SerializeMap;
        match self {
            Self::Object(fields) => {
                let mut map = serializer.serialize_map(Some(fields.len()))?;
                for (name, value) in fields {
                    map.serialize_entry(name, value)?;
                }
                map.end()
            }
            Self::Array(items) => items.serialize(serializer),
            Self::Scalar(value) => value.serialize(serializer),
        }
    }
}

impl WireJson {
    fn from_value(value: Value) -> Self {
        match value {
            Value::Object(fields) => Self::Object(
                fields
                    .into_iter()
                    .map(|(name, value)| (name, Self::from_value(value)))
                    .collect(),
            ),
            Value::Array(items) => Self::Array(items.into_iter().map(Self::from_value).collect()),
            scalar => Self::Scalar(scalar),
        }
    }

    fn get(&self, key: &str) -> Option<&Self> {
        let Self::Object(fields) = self else {
            return None;
        };
        fields
            .iter()
            .find(|(name, _)| name == key)
            .map(|(_, value)| value)
    }

    fn get_mut(&mut self, key: &str) -> Option<&mut Self> {
        let Self::Object(fields) = self else {
            return None;
        };
        fields
            .iter_mut()
            .find(|(name, _)| name == key)
            .map(|(_, value)| value)
    }

    fn items(&self) -> &[Self] {
        if let Self::Array(items) = self {
            items
        } else {
            &[]
        }
    }

    fn as_str(&self) -> Option<&str> {
        if let Self::Scalar(value) = self {
            value.as_str()
        } else {
            None
        }
    }

    fn json(&self) -> String {
        serde_json::to_string(self).expect("JSON values are serializable")
    }
}

impl WireChat {
    fn openai(body: &[u8], normalized: &GenerateParams) -> Result<Self, String> {
        let ordered: WireJson = serde_json::from_slice(body).map_err(|error| error.to_string())?;
        let original = ordered.get("messages").ok_or("messages are required")?;
        let mut messages = original.clone();
        if let WireJson::Array(messages) = &mut messages {
            for (message, normalized) in messages.iter_mut().zip(&normalized.messages) {
                if let WireJson::Object(fields) = message {
                    fields.retain(|(key, _)| {
                        !matches!(key.as_str(), "reasoning" | "reasoning_content")
                            || normalized.get(key).is_some()
                    });
                }
            }
        }
        Ok(Self {
            messages_json: messages.json(),
            tools_json: normalized
                .tools
                .as_ref()
                .and_then(|_| ordered.get("tools"))
                .map(WireJson::json),
        })
    }

    fn append_message(&mut self, message: &Value) {
        self.messages_json.pop();
        if self.messages_json.len() > 1 {
            self.messages_json.push(',');
        }
        self.messages_json.push_str(&message.to_string());
        self.messages_json.push(']');
    }
}

fn has_visual_content(value: &Value) -> bool {
    value.as_array().is_some_and(|items| {
        items
            .iter()
            .any(|part| match part.get("type").and_then(Value::as_str) {
                Some(
                    "image" | "image_url" | "input_image" | "video" | "video_url" | "input_video",
                ) => true,
                Some("tool_result") => has_visual_content(&part["content"]),
                _ => false,
            })
    })
}

fn reject_visual_request(body: &[u8], rejection: Option<&str>) -> Result<(), String> {
    let Some(rejection) = rejection else {
        return Ok(());
    };
    let raw: Value = serde_json::from_slice(body).map_err(|error| error.to_string())?;
    if has_visual_content(&raw["system"])
        || raw["messages"].as_array().is_some_and(|messages| {
            messages
                .iter()
                .any(|message| has_visual_content(&message["content"]))
        })
        || raw["input"].as_array().is_some_and(|items| {
            items
                .iter()
                .any(|item| has_visual_content(&item["content"]) || has_visual_content(&item["output"]))
        })
    {
        return Err(rejection.to_owned());
    }
    Ok(())
}

/// OpenAI's `usage.completion_tokens_details.reasoning_tokens`, when exact.
fn add_reasoning_tokens(usage: &mut Value, reasoning_tokens: Option<usize>) {
    if let Some(reasoning) = reasoning_tokens {
        usage["completion_tokens_details"] = json!({"reasoning_tokens": reasoning});
    }
}

pub(crate) fn add_generation_metrics(
    usage: &mut Value,
    stats: &GenerateStats,
    energy: Option<&scheduler::DecodeGpuEnergy>,
) {
    if let Some(counts) = stats.solospec {
        usage["solospec"] = json!(counts);
    }
    for (name, value) in [
        ("ttft_ms", stats.ttft_ms),
        ("decode_tok_s", stats.decode_tok_s),
        ("accept_rate_pct", stats.accept_rate_pct),
        ("mean_k", stats.mean_k),
        ("accepted_per_round", stats.accepted_per_round),
    ] {
        if let Some(value) = value.filter(|value| value.is_finite()) {
            usage[name] = json!(value);
        }
    }
    let Some(energy) = energy else {
        return;
    };
    let readings = [
        energy.decode_gpu_joules,
        energy.decode_gpu_watts,
        energy.gpu_tok_per_j,
    ];
    if readings.iter().all(|value| value.is_finite() && *value > 0.0) {
        usage["decode_gpu_joules"] = json!(energy.decode_gpu_joules);
        usage["decode_gpu_watts"] = json!(energy.decode_gpu_watts);
        usage["gpu_tok_per_j"] = json!(energy.gpu_tok_per_j);
        usage["gpu_energy_method"] = json!(energy.method);
    }
}

pub trait InferenceBackend {
    fn model_id(&self) -> &str;

    /// Opt in to strict text request options, template thinking control, and
    /// completion SSE finish/usage frames. Existing backends retain their wire format.
    fn strict_text_api() -> bool where Self: Sized { false }

    /// Whether this backend can call tools. Requests with tools get a 400 otherwise.
    fn supports_tools() -> bool where Self: Sized { true }

    /// A template-specific default, used only when the caller omits thinking settings.
    fn default_reasoning_effort() -> Option<f32> where Self: Sized { None }

    fn solospec_loaded(&self) -> bool { false }

    /// Configured serving capacity, which can be smaller than the model limit.
    fn max_seq_len(&self) -> Option<usize> { None }

    fn request_validator(&self) -> RequestValidator {
        text_prompt_validator()
    }

    /// Base model plus any loaded LoRA adapters exposed on `GET /v1/models`.
    fn listed_models(&self) -> Vec<ServedModelInfo> {
        vec![ServedModelInfo {
            id: self.model_id().to_owned(),
            root: None,
            parent: None,
        }]
    }

    /// Validates `requested` (`"model"` in request JSON) and returns the canonical model ID to echo.
    /// Return `Err(format!("{MODEL_NOT_FOUND_PREFIX} ..."))` for HTTP 404.
    /// The default resolves against `listed_models` (see `resolve_from_catalog`).
    fn resolve_requested_model(&self, requested: Option<&str>) -> Result<String, String> {
        resolve_from_catalog(&self.listed_models(), self.model_id(), requested)
    }

    /// Run on the scheduler thread before accepting jobs.
    fn worker_start(&mut self) {}

    /// Current CUDA VMM demand-paged KV memory accounting, if the backend uses VMM.
    fn vmm_stats(&self) -> Option<metrics::VmmMetricsSnapshot> {
        None
    }

    /// Run on the scheduler thread immediately *after* the finished generation response
    /// (`usage` + `[DONE]`) has been dispatched to the HTTP client, so post-turn L1 / `.bssd`
    /// persistence never blocks the end of a streamed sentence. Returns `true` if a `.bssd`
    /// SSD spill occurred.
    fn after_turn(&mut self) -> bool {
        false
    }

    /// Optional counter for engines that can report completed prefill chunks directly.
    fn set_prefill_counter(&mut self, _counter: Arc<std::sync::atomic::AtomicU64>) {}

    /// Number of `bare xray` watchers. Send `StreamEvent::XrayDraft` and `XrayRound` only
    /// while it is above zero.
    fn set_xray_active(&mut self, _active: Arc<AtomicUsize>) {}

    /// Whether every token of a watched reply comes with an `XrayRound`. Otherwise the server
    /// shows the text of replies without any as the target's own.
    fn reports_xray(&self) -> bool {
        false
    }

    fn multimodal_rejection(&self) -> Option<&'static str> {
        None
    }

    fn uses_ordered_chat(&self) -> bool {
        false
    }

    fn count_wire_tokens(
        &mut self,
        params: &GenerateParams,
        _wire: Option<&WireChat>,
    ) -> Result<usize, String> {
        self.count_tokens(params)
    }

    fn generate_wire_stream(
        &mut self,
        params: &GenerateParams,
        _wire: Option<&WireChat>,
        on_event: &mut dyn FnMut(StreamEvent) -> bool,
    ) -> Result<GenerateStats, String> {
        self.generate_stream(params, on_event)
    }

    /// Override when counting should skip generation-only limits.
    /// By default counts share the generation request validator.
    fn count_tokens_validator(&self) -> Option<RequestValidator> {
        None
    }

    fn count_tokens(&mut self, _params: &GenerateParams) -> Result<usize, String> {
        Err("token counting is unavailable on this backend".into())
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
    fn generate_stream(
        &mut self,
        params: &GenerateParams,
        on_event: &mut dyn FnMut(StreamEvent) -> bool,
    ) -> Result<GenerateStats, String>;

    /// Also poll during long prefills and tokens that produce no visible text.
    fn generate_cancellable(
        &mut self,
        params: &GenerateParams,
        cancelled: &dyn Fn() -> bool,
        on_event: &mut dyn FnMut(StreamEvent) -> bool,
    ) -> Result<GenerateStats, String> {
        if cancelled() {
            return Ok(GenerateStats::default());
        }
        let event_sink = on_event;
        let mut checked_event = |event| !cancelled() && event_sink(event);
        self.generate_stream(params, &mut checked_event)
    }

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
}

#[derive(Debug, Deserialize)]
#[serde(untagged, expecting = "a prompt string or a flat array of unsigned token IDs")]
enum CompletionPrompt {
    Text(String),
    TokenIds(Vec<u32>),
}

#[derive(Debug, Deserialize)]
struct CompletionReq {
    #[serde(default)]
    model: Option<String>,
    prompt: CompletionPrompt,
    #[serde(flatten)]
    extra: ExtraOptions,
    #[serde(default, deserialize_with = "present_budget")]
    max_tokens: Option<Value>,
    #[serde(default = "one_choice")]
    n: usize,
    #[serde(default)]
    stream: bool,
    #[serde(default)]
    temperature: Option<f32>,
    #[serde(default)]
    top_p: Option<f32>,
    #[serde(default)]
    top_k: Option<i64>,
    #[serde(default)]
    min_p: Option<f32>,
    #[serde(default)]
    presence_penalty: Option<f32>,
    #[serde(default)]
    repetition_penalty: Option<f32>,
    #[serde(default)]
    seed: Option<u64>,
    #[serde(default)]
    stop: Option<Value>,
}

#[derive(Debug, Deserialize)]
struct ChatCompletionReq {
    #[serde(default)]
    model: Option<String>,
    messages: Vec<Value>,
    enable_thinking: Option<bool>,
    chat_template_kwargs: Option<Value>,
    #[serde(default, deserialize_with = "present_budget")]
    max_completion_tokens: Option<Value>,
    #[serde(default, deserialize_with = "present_budget")]
    max_tokens: Option<Value>,
    #[serde(flatten)]
    extra: ExtraOptions,
    #[serde(default = "one_choice")]
    n: usize,
    #[serde(default)]
    stream: bool,
    #[serde(default)]
    reasoning_effort: Option<Value>,
    #[serde(default)]
    temperature: Option<f32>,
    #[serde(default)]
    top_p: Option<f32>,
    #[serde(default)]
    top_k: Option<i64>,
    #[serde(default)]
    min_p: Option<f32>,
    #[serde(default)]
    presence_penalty: Option<f32>,
    #[serde(default)]
    repetition_penalty: Option<f32>,
    #[serde(default)]
    seed: Option<u64>,
    #[serde(default)]
    stop: Option<Value>,
    #[serde(default)]
    tools: Option<Vec<Value>>,
    #[serde(default)]
    tool_choice: Option<Value>,
    #[serde(default)]
    response_format: ResponseFormat,
    #[serde(default = "enabled_by_default")]
    refusal_guard: bool,
}

#[derive(Debug, Deserialize, Default)]
#[serde(deny_unknown_fields)]
struct TemplateKwargs {
    enable_thinking: Option<bool>,
}

type ExtraOptions = std::collections::BTreeMap<String, Value>;

#[derive(Clone, Copy)]
struct Streaming {
    enabled: bool,
    include_usage: Option<bool>,
}

impl Streaming {
    fn openai(enabled: bool, extra: &mut ExtraOptions) -> Self {
        let include_usage = extra.get("stream_options")
            .and_then(Value::as_object)
            .filter(|options| options.len() == 1)
            .and_then(|options| options.get("include_usage"))
            .and_then(Value::as_bool);
        if include_usage.is_some() {
            extra.remove("stream_options");
        }
        Self { enabled, include_usage }
    }
}

/// OpenAI fields that change nothing about a stateless, local generation.
const IGNORED_OPTIONS: [&str; 8] = [
    "model", // the caller has already read it
    "metadata",
    "prompt_cache_key",
    "prompt_cache_retention",
    "safety_identifier",
    "service_tier",
    "store",
    "user",
];

/// The names of the options that ask for something this server does not do. Clients also send
/// options that they do not use, set to `null` or to the default.
fn unsupported_options(extra: ExtraOptions) -> Vec<String> {
    let is_default = |key: &str, value: &Value| match key {
        "frequency_penalty" | "top_logprobs" => value.as_f64() == Some(0.0),
        "logprobs" | "echo" => *value == false,
        "parallel_tool_calls" => *value == true,
        "best_of" => *value == 1,
        "logit_bias" => value.as_object().is_some_and(serde_json::Map::is_empty),
        "modalities" => *value == json!(["text"]),
        _ => false,
    };
    extra
        .into_iter()
        .filter(|(key, value)| {
            !value.is_null() && !IGNORED_OPTIONS.contains(&key.as_str()) && !is_default(key, value)
        })
        .map(|(key, _)| key)
        .collect()
}

/// Rejects what the backend would otherwise silently leave out.
fn reject_unsupported<B: BatchInferenceBackend>(params: &GenerateParams) -> Result<(), String> {
    if !params.unsupported_options.is_empty() {
        return Err(format!("unsupported request options: {}", params.unsupported_options.join(", ")));
    }
    let has_tools = params.tools.as_ref().is_some_and(|tools| !tools.is_empty());
    let chooses = params.tool_choice.as_ref().is_some_and(|choice| !choice.is_null() && choice != "none");
    if !B::supports_tools() && (has_tools || chooses) {
        return Err("this model does not support tools; remove tools and tool_choice".into());
    }
    Ok(())
}

fn enabled_by_default() -> bool {
    true
}

fn one_choice() -> usize { 1 }

fn validate_choices(n: usize, stream: bool, temperature: f32) -> Result<(), String> {
    if !(1..=8).contains(&n) {
        return Err("n must be between 1 and 8".into());
    }
    if n > 1 && (stream || !temperature.is_finite() || temperature <= 0.0) {
        return Err("n greater than 1 requires non-streaming requests with positive temperature".into());
    }
    Ok(())
}

fn parse_explicit_token_limit(value: &Value, field: &str) -> Result<usize, String> {
    value
        .as_u64()
        .and_then(|limit| usize::try_from(limit).ok())
        .filter(|&limit| limit > 0)
        .ok_or_else(|| format!("{field} must be a positive integer"))
}

fn parse_token_limit(value: Option<&Value>, field: &str, default: usize) -> Result<usize, String> {
    match value.filter(|v| !v.is_null()) {
        None => Ok(default),
        Some(v) => parse_explicit_token_limit(v, field),
    }
}

fn parse_completion_request(
    body: &[u8],
    defaults: &SamplingDefaults,
) -> Result<(CompletionReq, usize, ResolvedSampling), String> {
    let parsed: CompletionReq = serde_json::from_slice(body).map_err(|e| e.to_string())?;
    let max_tokens = parse_token_limit(parsed.max_tokens.as_ref(), "max_tokens", default_max_tokens())?;
    let sampling = resolve_openai_sampling(
        defaults,
        parsed.temperature,
        parsed.top_p,
        parsed.top_k,
        parsed.min_p,
        parsed.presence_penalty,
        parsed.repetition_penalty,
    )?;
    Ok((parsed, max_tokens, sampling))
}

/// OpenAI's ranges: temperature 0..=2 (0 is greedy) and top_p 0..=1.
fn validate_sampling(
    temperature: Option<f32>,
    top_p: Option<f32>,
    min_p: Option<f32>,
) -> Result<(), String> {
    if temperature.is_some_and(|t| !(0.0..=2.0).contains(&t)) {
        return Err("temperature must be between 0 and 2".into());
    }
    if top_p.is_some_and(|p| !(0.0..=1.0).contains(&p)) {
        return Err("top_p must be between 0 and 1".into());
    }
    if min_p.is_some_and(|p| !(0.0..=1.0).contains(&p)) {
        return Err("min_p must be between 0 and 1".into());
    }
    Ok(())
}

/// Validates explicit `top_k`, `presence_penalty` and `repetition_penalty` and
/// returns the explicit `top_k` (`-1`, vLLM's spelling, becomes `0`; both disable
/// it). `presence_penalty` is OpenAI's `-2..=2`; `repetition_penalty` must be
/// finite in `(0, 4]`.
fn validate_penalties(
    top_k: Option<i64>,
    presence_penalty: Option<f32>,
    repetition_penalty: Option<f32>,
) -> Result<Option<usize>, String> {
    let top_k = top_k
        .map(|k| match k {
            -1 => Ok(0),
            k => usize::try_from(k).map_err(|_| String::from("top_k must be a non-negative integer or -1")),
        })
        .transpose()?;
    if presence_penalty.is_some_and(|p| !p.is_finite() || !(-2.0..=2.0).contains(&p)) {
        return Err("presence_penalty must be between -2 and 2".into());
    }
    if repetition_penalty.is_some_and(|r| !r.is_finite() || r <= 0.0 || r > 4.0) {
        return Err("repetition_penalty must be greater than 0 and at most 4".into());
    }
    Ok(top_k)
}

/// Reject what would otherwise generate from an empty or partial prompt.
fn validate_chat_messages(messages: &[Value]) -> Result<(), String> {
    if messages.is_empty() {
        return Err("messages must be a nonempty array".into());
    }
    for (i, message) in messages.iter().enumerate() {
        let role = message.get("role").and_then(Value::as_str).unwrap_or_default();
        if !matches!(role, "system" | "developer" | "user" | "assistant" | "tool") {
            return Err(format!(
                "messages[{i}].role must be system, developer, user, assistant or tool"
            ));
        }
        // Assistant turns may carry only tool_calls or reasoning; every other turn needs content.
        if role != "assistant" && !matches!(message.get("content"), Some(Value::String(_) | Value::Array(_))) {
            return Err(format!("messages[{i}].content is required for {role} messages"));
        }
    }
    Ok(())
}

#[cfg(test)]
fn parse_chat_request<B: BatchInferenceBackend>(body: &[u8]) -> Result<(GenerateParams, Streaming), String> {
    parse_chat_request_with_defaults::<B>(body, &SamplingDefaults::default())
}

fn parse_chat_request_with_defaults<B: BatchInferenceBackend>(
    body: &[u8],
    defaults: &SamplingDefaults,
) -> Result<(GenerateParams, Streaming), String> {
    let mut parsed: ChatCompletionReq = serde_json::from_slice(body).map_err(|e| e.to_string())?;
    let max_completion_tokens = parsed
        .max_completion_tokens
        .as_ref()
        .filter(|v| !v.is_null())
        .map(|value| parse_explicit_token_limit(value, "max_completion_tokens"))
        .transpose()?;
    let legacy_max_tokens = parsed
        .max_tokens
        .as_ref()
        .filter(|v| !v.is_null())
        .map(|value| parse_explicit_token_limit(value, "max_tokens"))
        .transpose()?;
    let max_tokens = if B::strict_text_api() {
        completion_budget(parsed.max_tokens.as_ref(), parsed.max_completion_tokens.as_ref())?
    } else {
        max_completion_tokens.or(legacy_max_tokens).unwrap_or_else(default_chat_max_tokens)
    };
    validate_chat_messages(&parsed.messages)?;
    let sampling = resolve_openai_sampling(
        defaults,
        parsed.temperature,
        parsed.top_p,
        parsed.top_k,
        parsed.min_p,
        parsed.presence_penalty,
        parsed.repetition_penalty,
    )?;
    // The resolved temperature, so `n > 1` works with a positive server default.
    validate_choices(parsed.n, parsed.stream, sampling.temperature)?;
    let thinking = ChatTemplateKwargs::from_request(parsed.chat_template_kwargs, B::strict_text_api())?;
    let reasoning_effort = thinking.resolve(
        parsed.enable_thinking,
        parsed.reasoning_effort.as_ref(),
        None,
        B::default_reasoning_effort().unwrap_or(0.9),
    )?;
    thinking.apply_to_history(&mut parsed.messages);
    let stop = parse_stop_sequences(parsed.stop, B::strict_text_api())?;
    if parsed.response_format.is_structured() {
        if !stop.is_empty() {
            return Err(
                "stop sequences cannot be combined with a structured response_format".into(),
            );
        }
        if parsed.tools.as_ref().is_some_and(|tools| !tools.is_empty())
            && parsed.tool_choice.as_ref().and_then(Value::as_str) != Some("none")
        {
            return Err(
                "structured response_format requires tool_choice: none when tools are present"
                    .into(),
            );
        }
        B::validate_response_format(&parsed.response_format)
            .map_err(|e| format!("invalid response_format: {e}"))?;
    }
    let (_, prompt, image_urls) = extract_chat_multimodal(&parsed.messages)?;
    let streaming = Streaming::openai(parsed.stream, &mut parsed.extra);
    Ok((
        GenerateParams {
            requested_model: parsed.model,
            prompt,
            prompt_ids: None,
            unsupported_options: unsupported_options(parsed.extra),
            messages: parsed.messages,
            tools: parsed.tools,
            tool_choice: parsed.tool_choice,
            is_chat: true,
            max_tokens,
            temperature: sampling.temperature,
            top_p: sampling.top_p,
            top_k: sampling.top_k,
            min_p: sampling.min_p,
            presence_penalty: sampling.presence_penalty,
            repetition_penalty: sampling.repetition_penalty,
            seed: parsed.seed,
            stop,
            reasoning_effort,
            image_urls,
            response_format: parsed.response_format,
            refusal_guard: parsed.refusal_guard,
            choice_index: 0,
            choice_count: parsed.n,
            retain_prompt: true,
        },
        streaming,
    ))
}

// Distinguish omission from an explicit value (including null, which is invalid).
fn present_budget<'de, D: serde::Deserializer<'de>>(d: D) -> Result<Option<Value>, D::Error> {
    Value::deserialize(d).map(Some)
}

fn completion_budget(primary: Option<&Value>, alias: Option<&Value>) -> Result<usize, String> {
    let primary = primary.map(|v| parse_explicit_token_limit(v, "max_tokens")).transpose()?;
    let alias = alias.map(|v| parse_explicit_token_limit(v, "max_completion_tokens")).transpose()?;
    if primary.zip(alias).is_some_and(|(a, b)| a != b) {
        return Err("conflicting max_tokens and max_completion_tokens".into());
    }
    Ok(primary.or(alias).unwrap_or_else(default_max_tokens))
}

fn default_max_tokens() -> usize {
    512
}

/// OpenAI `/v1/chat/completions` clients (Hermes, OpenAI SDK, OpenCode, etc.) omit
/// `max_completion_tokens` / `max_tokens` when they want unrestricted generation up to the
/// remaining context budget; every backend clamps against `max_seq_len - prompt_tokens`.
fn default_chat_max_tokens() -> usize {
    32_768
}

fn parse_stop_sequences(val: Option<Value>, strict: bool) -> Result<Vec<String>, String> {
    let error = "expected a stop string or an array of stop strings";
    Ok(match val {
        Some(Value::String(s)) => if s.is_empty() { Vec::new() } else { vec![s] },
        Some(Value::Array(entries)) => {
            if strict && entries.iter().any(|v| !v.is_string()) { return Err(error.into()); }
            entries.into_iter().filter_map(|v| match v {
                Value::String(s) if !s.is_empty() => Some(s),
                _ => None,
            }).collect()
        }
        Some(_) if strict => return Err(error.into()),
        _ => Vec::new(),
    })
}

#[derive(Debug, Default, Deserialize)]
struct ChatTemplateKwargs {
    enable_thinking: Option<bool>,
    preserve_thinking: Option<bool>,
}

impl ChatTemplateKwargs {
    /// Strict text backends reject kwargs their template does not take.
    fn from_request(kwargs: Option<Value>, strict: bool) -> Result<Self, String> {
        let Some(kwargs) = kwargs else {
            return Ok(Self::default());
        };
        if strict {
            serde_json::from_value::<TemplateKwargs>(kwargs)
                .map(|kwargs| Self { enable_thinking: kwargs.enable_thinking, ..Default::default() })
        } else {
            serde_json::from_value(kwargs)
        }
        .map_err(|e| format!("invalid chat_template_kwargs: {e}"))
    }

    fn resolve(
        &self,
        enable_thinking: Option<bool>,
        reasoning_effort: Option<&Value>,
        // Anthropic's native thinking setting carries both an on/off flag and a budget.
        native_thinking: Option<(bool, f32)>,
        default_effort: f32,
    ) -> Result<f32, String> {
        let mut enabled = None;
        let flags = [
            enable_thinking,
            self.enable_thinking,
            native_thinking.map(|(flag, _)| flag),
        ];
        for flag in flags.into_iter().flatten() {
            if enabled.is_some_and(|previous| previous != flag) {
                return Err("conflicting thinking settings: enable_thinking values disagree".into());
            }
            enabled = Some(flag);
        }
        let explicit = reasoning_effort
            .filter(|value| !value.is_null())
            .map(|value| parse_effort(Some(value)))
            .transpose()?;
        if let (Some(enabled), Some(effort)) = (enabled, explicit) {
            if enabled != (effort > 0.0) {
                return Err("conflicting thinking settings: enable_thinking disagrees with reasoning_effort".into());
            }
        }
        let default = match enabled {
            Some(true) => 0.9,
            Some(false) => 0.0,
            None => default_effort,
        };
        Ok(explicit
            .or(native_thinking.map(|(_, effort)| effort))
            .unwrap_or(default))
    }

    fn apply_to_history(&self, messages: &mut [Value]) {
        if self.preserve_thinking != Some(false) {
            return;
        }
        if let Some(last_user) = messages.iter().rposition(|message| message["role"] == "user") {
            for message in &mut messages[..last_user] {
                if message["role"] == "assistant" {
                    let fields = message.as_object_mut().expect("assistant message is an object");
                    fields.remove("reasoning_content");
                    fields.remove("reasoning");
                }
            }
        }
    }
}

// Keep in sync with `parse_reasoning_effort_str` in crates/bare-model/src/tokenizer.rs (CLI
// `--reasoning-effort`; bare-server cannot depend on bare-model) and README.md: same names,
// values and 0.0..=0.99 range. HTTP chat requests default to 0.9.
fn parse_effort(val: Option<&Value>) -> Result<f32, String> {
    let Some(v) = val else {
        return Ok(0.9);
    };
    if v.is_null() {
        return Ok(0.9);
    }
    if let Some(s) = v.as_str() {
        return match s.trim() {
            "off" | "none" => Ok(0.0),
            "minimal" => Ok(0.1),
            "low" => Ok(0.2),
            "medium" => Ok(0.7),
            "high" => Ok(0.9),
            "xhigh" | "max" => Ok(0.99),
            other => match other.parse() {
                Ok(num) => numeric_effort(num),
                Err(_) => Err(format!("unknown reasoning_effort: {other}")),
            },
        };
    }
    if let Some(num) = v.as_f64() {
        return numeric_effort(num);
    }
    Err(format!("invalid reasoning_effort: {v}"))
}

fn numeric_effort(num: f64) -> Result<f32, String> {
    if !(0.0..=0.99).contains(&num) {
        return Err(format!("reasoning_effort must be in [0.0, 0.99], got {num}"));
    }
    let effort = num as f32;
    // Keep a positive request enabled even if the legacy f32 would underflow.
    Ok(if num > 0.0 && effort == 0.0 {
        f32::from_bits(1)
    } else {
        effort
    })
}

fn extract_content_parts(val: &Value, images: &mut Vec<String>) -> String {
    match val {
        Value::String(s) => s.clone(),
        Value::Array(arr) => {
            let mut text_parts = Vec::new();
            for item in arr {
                let kind = item.get("type").and_then(|t| t.as_str()).unwrap_or("text");
                if kind == "text" || kind == "input_text" {
                    if let Some(t) = item.get("text").and_then(|v| v.as_str()) {
                        text_parts.push(t.to_string());
                    }
                } else if kind == "image_url" || kind == "input_image" || kind == "image" {
                    if let Some(url) = item
                        .get("image_url")
                        .and_then(|u| u.get("url").or_else(|| u.as_str().map(|_| u)))
                        .and_then(|u| u.as_str())
                        .or_else(|| item.get("url").and_then(|u| u.as_str()))
                    {
                        images.push(url.to_string());
                    }
                }
            }
            text_parts.join("")
        }
        _ => val.to_string(),
    }
}

pub fn extract_chat_multimodal(
    messages: &[Value],
) -> Result<(Option<String>, String, Vec<String>), String> {
    let mut sys: Option<String> = None;
    let mut user: Option<String> = None;
    let mut tool: Option<String> = None;
    let mut images: Vec<String> = Vec::new();
    for m in messages {
        let role = m.get("role").and_then(|r| r.as_str()).unwrap_or("");
        let mut msg_images = Vec::new();
        let content = m
            .get("content")
            .map(|c| extract_content_parts(c, &mut msg_images))
            .unwrap_or_default();
        match role {
            "system" => sys = Some(content),
            "user" => {
                user = Some(content);
                images.extend(msg_images);
            }
            "tool" => {
                tool = Some(content);
                images.extend(msg_images);
            }
            "assistant" => images.extend(msg_images),
            _ => {}
        }
    }
    let u = user.or(tool).ok_or_else(|| String::from("no user message in chat request"))?;
    Ok((sys, u, images))
}

pub fn extract_chat_prompt(messages: &[Value]) -> Result<(Option<String>, String), String> {
    let (sys, u, _) = extract_chat_multimodal(messages)?;
    Ok((sys, u))
}

struct RequestHead {
    method: String,
    path: String,
    version: String,
    headers: HashMap<String, String>,
    content_len: usize,
    /// The body uses `Transfer-Encoding: chunked`; `content_len` is then zero.
    chunked: bool,
}

impl RequestHead {
    /// HTTP/1.1 defaults to persistent connections; HTTP/1.0 needs an explicit
    /// `Connection: keep-alive`. `Connection: close` always wins.
    fn wants_keep_alive(&self) -> bool {
        let connection = self.headers.get("connection").map(String::as_str).unwrap_or("");
        let has = |token: &str| connection.split(',').any(|v| v.trim().eq_ignore_ascii_case(token));
        if has("close") {
            return false;
        }
        self.version == "HTTP/1.1" || has("keep-alive")
    }
}

struct DeadlineReader<'a> {
    stream: &'a TcpStream,
    deadline: Instant,
    idle_timeout: Duration,
}

impl Read for DeadlineReader<'_> {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        let remaining = self.deadline.saturating_duration_since(Instant::now());
        if remaining.is_zero() {
            return Err(std::io::ErrorKind::TimedOut.into());
        }
        self.stream.set_read_timeout(Some(remaining.min(self.idle_timeout)))?;
        let read = self.stream.read(buf)?;
        if Instant::now() >= self.deadline {
            return Err(std::io::ErrorKind::TimedOut.into());
        }
        Ok(read)
    }
}

/// A request rejected while reading it, with the status to answer.
#[derive(Debug, PartialEq, Eq)]
struct HttpError {
    status: &'static str,
    message: String,
}

impl HttpError {
    fn new(status: &'static str, message: impl Into<String>) -> Self {
        Self { status, message: message.into() }
    }
}

const BAD_REQUEST: &str = "400 Bad Request";
const REQUEST_TIMEOUT: &str = "408 Request Timeout";
const PAYLOAD_TOO_LARGE: &str = "413 Payload Too Large";
const HEADERS_TOO_LARGE: &str = "431 Request Header Fields Too Large";
/// Longest accepted chunk-size line, including any chunk extension.
const MAX_CHUNK_LINE_BYTES: usize = 4 * 1024;

fn request_read_error(error: std::io::Error, stage: &str) -> HttpError {
    match error.kind() {
        std::io::ErrorKind::TimedOut | std::io::ErrorKind::WouldBlock => {
            HttpError::new(REQUEST_TIMEOUT, format!("{stage} timed out"))
        }
        _ => HttpError::new(BAD_REQUEST, format!("failed to read {stage}: {error}")),
    }
}

enum Line {
    Complete(Vec<u8>),
    /// The line did not end within `limit` bytes.
    TooLong,
    /// The peer closed the connection before the line ended.
    Eof,
}

/// Reads one `\n`-terminated line of at most `limit` bytes (terminator included) without
/// ever buffering more than `limit + 1` bytes, so a line with no newline cannot grow
/// memory without bound.
fn read_bounded_line<R: BufRead>(reader: &mut R, limit: usize, stage: &str) -> Result<Line, HttpError> {
    let mut buf = Vec::new();
    reader
        .by_ref()
        .take(limit as u64 + 1)
        .read_until(b'\n', &mut buf)
        .map_err(|error| request_read_error(error, stage))?;
    Ok(if buf.last() == Some(&b'\n') && buf.len() <= limit {
        Line::Complete(buf)
    } else if buf.len() > limit {
        Line::TooLong
    } else {
        Line::Eof
    })
}

fn trim_line_end(line: &[u8]) -> &[u8] {
    let line = line.strip_suffix(b"\n").unwrap_or(line);
    line.strip_suffix(b"\r").unwrap_or(line)
}

fn read_request_head(reader: &mut impl BufRead) -> Result<RequestHead, HttpError> {
    let req_line = match read_bounded_line(reader, MAX_REQUEST_LINE_BYTES, "request headers")? {
        Line::Complete(line) => line,
        Line::TooLong => {
            return Err(HttpError::new(
                BAD_REQUEST,
                format!("request line exceeds {MAX_REQUEST_LINE_BYTES} bytes"),
            ))
        }
        Line::Eof => return Err(HttpError::new(BAD_REQUEST, "empty or truncated request line")),
    };
    let req_line = std::str::from_utf8(trim_line_end(&req_line))
        .map_err(|_| HttpError::new(BAD_REQUEST, "request line is not valid UTF-8"))?;
    let mut parts = req_line.split_whitespace();
    let method = parts.next().unwrap_or("").to_string();
    if method.is_empty() {
        return Err(HttpError::new(BAD_REQUEST, "missing request method"));
    }
    let path = parts
        .next()
        .unwrap_or("/")
        .split('?')
        .next()
        .unwrap_or("/")
        .to_string();
    let version = parts.next().unwrap_or("HTTP/1.0").to_string();

    let mut headers = HashMap::new();
    let mut content_len: Option<usize> = None;
    let mut transfer_encoding: Option<String> = None;
    let (mut header_bytes, mut header_count) = (0usize, 0usize);
    loop {
        let remaining = MAX_HEADER_BYTES - header_bytes;
        let line = match read_bounded_line(reader, remaining, "request headers")? {
            Line::Complete(line) => line,
            Line::TooLong => {
                return Err(HttpError::new(
                    HEADERS_TOO_LARGE,
                    format!("request headers exceed {MAX_HEADER_BYTES} bytes"),
                ))
            }
            Line::Eof => return Err(HttpError::new(BAD_REQUEST, "request headers ended unexpectedly")),
        };
        header_bytes += line.len();
        let line = trim_line_end(&line);
        if line.is_empty() {
            break;
        }
        header_count += 1;
        if header_count > MAX_HEADER_COUNT {
            return Err(HttpError::new(
                HEADERS_TOO_LARGE,
                format!("more than {MAX_HEADER_COUNT} request headers"),
            ));
        }
        let line = std::str::from_utf8(line)
            .map_err(|_| HttpError::new(BAD_REQUEST, "request header is not valid UTF-8"))?;
        let Some((k, v)) = line.split_once(':') else {
            return Err(HttpError::new(BAD_REQUEST, "malformed request header"));
        };
        let key = k.trim().to_ascii_lowercase();
        let val = v.trim().to_string();
        match key.as_str() {
            // Repeated headers form one list of codings.
            "transfer-encoding" => match &mut transfer_encoding {
                Some(codings) => {
                    codings.push(',');
                    codings.push_str(&val);
                }
                None => transfer_encoding = Some(val.clone()),
            },
            "content-length" => {
                let len = (!val.is_empty() && val.bytes().all(|b| b.is_ascii_digit()))
                    .then(|| val.parse::<usize>().ok())
                    .flatten()
                    .ok_or_else(|| HttpError::new(BAD_REQUEST, "invalid Content-Length"))?;
                if content_len.is_some_and(|prev| prev != len) {
                    return Err(HttpError::new(BAD_REQUEST, "conflicting Content-Length headers"));
                }
                content_len = Some(len);
            }
            _ => {}
        }
        headers.insert(key, val);
    }

    if let Some(codings) = &transfer_encoding {
        // RFC 9112 section 6.1: ambiguous framing is how requests are smuggled.
        if content_len.is_some() {
            return Err(HttpError::new(
                BAD_REQUEST,
                "Transfer-Encoding and Content-Length cannot be combined",
            ));
        }
        if !codings.eq_ignore_ascii_case("chunked") {
            return Err(HttpError::new(
                "501 Not Implemented",
                "unsupported Transfer-Encoding; send chunked or Content-Length",
            ));
        }
        if version != "HTTP/1.1" {
            return Err(HttpError::new(BAD_REQUEST, "Transfer-Encoding requires HTTP/1.1"));
        }
    }

    Ok(RequestHead {
        method,
        path,
        version,
        headers,
        content_len: content_len.unwrap_or(0),
        chunked: transfer_encoding.is_some(),
    })
}

fn read_request_body(
    reader: &mut impl Read,
    content_len: usize,
    max_body_bytes: usize,
) -> Result<Vec<u8>, HttpError> {
    if content_len > max_body_bytes {
        return Err(HttpError::new(
            PAYLOAD_TOO_LARGE,
            format!("request body of {content_len} bytes exceeds the {max_body_bytes}-byte limit"),
        ));
    }
    let mut body = vec![0u8; content_len];
    reader
        .read_exact(&mut body)
        .map_err(|error| request_read_error(error, "request body"))?;
    Ok(body)
}

/// Reads one line of chunked framing, without its mandatory `\r\n`.
fn read_chunk_line(
    reader: &mut impl BufRead,
    limit: usize,
    too_long: impl FnOnce() -> HttpError,
) -> Result<Vec<u8>, HttpError> {
    match read_bounded_line(reader, limit, "request body")? {
        Line::Complete(mut line) => {
            if !line.ends_with(b"\r\n") || line[..line.len() - 2].contains(&b'\r') {
                return Err(HttpError::new(BAD_REQUEST, "chunked body lines must end with CRLF"));
            }
            line.truncate(line.len() - 2);
            Ok(line)
        }
        Line::TooLong => Err(too_long()),
        Line::Eof => Err(HttpError::new(BAD_REQUEST, "chunked body ended unexpectedly")),
    }
}

/// The size in a `chunk-size [ BWS ";" chunk-ext ]` line; sizes beyond `usize` saturate.
fn parse_chunk_size(line: &[u8]) -> Result<usize, HttpError> {
    let digits = match line.iter().position(|&b| b == b';') {
        Some(end) => line[..end].trim_ascii_end(),
        None => line,
    };
    // `from_str_radix` alone would also accept a leading `+`.
    if digits.is_empty() || !digits.iter().all(u8::is_ascii_hexdigit) {
        return Err(HttpError::new(BAD_REQUEST, "invalid chunk size"));
    }
    let digits = std::str::from_utf8(digits).expect("hex digits are ASCII");
    Ok(usize::from_str_radix(digits, 16).unwrap_or(usize::MAX))
}

/// Decodes a `Transfer-Encoding: chunked` body of at most `max_body_bytes`, through its
/// trailers, which are checked and discarded. `admit` sees the decoded size including each
/// chunk before that chunk is read, so the caller can extend its deadline.
fn read_chunked_body<R: BufRead>(
    reader: &mut R,
    max_body_bytes: usize,
    mut admit: impl FnMut(&mut R, usize),
) -> Result<Vec<u8>, HttpError> {
    let mut body = Vec::new();
    loop {
        let line = read_chunk_line(reader, MAX_CHUNK_LINE_BYTES, || {
            HttpError::new(BAD_REQUEST, format!("chunk size line exceeds {MAX_CHUNK_LINE_BYTES} bytes"))
        })?;
        let size = parse_chunk_size(&line)?;
        if size == 0 {
            break;
        }
        if size > max_body_bytes - body.len() {
            return Err(HttpError::new(
                PAYLOAD_TOO_LARGE,
                format!("chunked request body exceeds the {max_body_bytes}-byte limit"),
            ));
        }
        admit(reader, body.len() + size);
        // Grows with the bytes received, never ahead of them to the declared size.
        let read = reader
            .by_ref()
            .take(size as u64)
            .read_to_end(&mut body)
            .map_err(|error| request_read_error(error, "request body"))?;
        if read != size {
            return Err(HttpError::new(BAD_REQUEST, "chunked body ended unexpectedly"));
        }
        let mut end = [0u8; 2];
        reader.read_exact(&mut end).map_err(|error| request_read_error(error, "request body"))?;
        if end != *b"\r\n" {
            return Err(HttpError::new(BAD_REQUEST, "chunk data must end with CRLF"));
        }
    }

    let (mut trailer_bytes, mut trailer_count) = (0usize, 0usize);
    loop {
        let line = read_chunk_line(reader, MAX_HEADER_BYTES - trailer_bytes, || {
            HttpError::new(HEADERS_TOO_LARGE, format!("request trailers exceed {MAX_HEADER_BYTES} bytes"))
        })?;
        if line.is_empty() {
            return Ok(body);
        }
        trailer_bytes += line.len() + 2;
        trailer_count += 1;
        if trailer_count > MAX_HEADER_COUNT {
            return Err(HttpError::new(
                HEADERS_TOO_LARGE,
                format!("more than {MAX_HEADER_COUNT} request trailers"),
            ));
        }
        if !line.contains(&b':') {
            return Err(HttpError::new(BAD_REQUEST, "malformed request trailer"));
        }
    }
}

thread_local! {
    /// CORS header block for responses written on this thread. Every connection is
    /// handled on its own thread, which sets this from `ServeConfig::cors_origin`
    /// before writing anything; it is empty (no CORS headers) otherwise.
    static CORS_HEADERS: RefCell<String> = const { RefCell::new(String::new()) };
    /// `Connection` header value for the response currently being written. Set
    /// per request from the client's version/`Connection` header and the keep-alive
    /// cap; defaults to `close` for rejection threads and streaming responses.
    static CONNECTION_HEADER: RefCell<&'static str> = const { RefCell::new("close") };
}

fn connection_header() -> &'static str {
    CONNECTION_HEADER.with(|value| *value.borrow())
}

fn set_keep_alive(keep_alive: bool) {
    CONNECTION_HEADER.with(|value| *value.borrow_mut() = if keep_alive { "keep-alive" } else { "close" });
}

/// Connection-side handle for one request's stage timings. The worker stamps
/// queue/admit/first-token/finish into the shared anchors; the connection owns
/// the parse and end-to-end timestamps.
#[derive(Clone)]
struct RequestTiming {
    started: Instant,
    parse_done: Instant,
    stamps: Arc<scheduler::RequestStamps>,
}

impl RequestTiming {
    fn new(started: Instant, parse_done: Instant, stamps: Arc<scheduler::RequestStamps>) -> Self {
        Self { started, parse_done, stamps }
    }

    fn stages(&self) -> RequestTimings {
        let mut stages = self.stamps.stages();
        stages.parse_ms = self.parse_done.saturating_duration_since(self.started).as_secs_f64() * 1000.0;
        stages.total_ms = self.started.elapsed().as_secs_f64() * 1000.0;
        stages
    }

    /// Sets the `Server-Timing` header for the response about to be written.
    fn set_header(&self) {
        let value = self.stages().server_timing();
        if !value.is_empty() {
            metrics::set_server_timing(value);
        }
    }

    /// Aggregates the stages into Prometheus metrics (all response kinds).
    fn record(&self, metrics: &ServerMetrics) {
        metrics.record_stages(&self.stages());
    }
}

fn cors_header_block(origin: Option<&str>) -> String {
    let Some(origin) = origin else {
        return String::new();
    };
    let vary = if origin == "*" { "" } else { "Vary: Origin\r\n" };
    format!(
        "Access-Control-Allow-Origin: {origin}\r\n{vary}Access-Control-Allow-Methods: GET, POST, OPTIONS\r\nAccess-Control-Allow-Headers: Content-Type, Authorization, x-api-key, anthropic-version, anthropic-beta\r\n"
    )
}

/// Headers for every response: CORS (when configured) and `X-Bare-Execution`.
fn response_header_block(config: &ServeConfig) -> String {
    let mut block = cors_header_block(config.cors_origin.as_deref());
    if let Some(execution) = config.execution.as_deref() {
        block.push_str(&format!("X-Bare-Execution: {execution}\r\n"));
    }
    block
}

fn validate_execution(value: &str) -> Result<(), String> {
    if value.is_empty() || !value.bytes().all(|b| (b' '..=b'~').contains(&b)) {
        return Err(format!("invalid execution label {value:?}: expected printable ASCII"));
    }
    Ok(())
}

/// The response headers configured for the current connection (possibly empty).
pub(crate) fn cors_headers() -> String {
    CORS_HEADERS.with(|h| h.borrow().clone())
}

fn validate_cors_origin(origin: &str) -> Result<(), String> {
    if origin.is_empty() || origin.bytes().any(|b| b.is_ascii_control() || b == b' ') {
        return Err(format!("invalid CORS origin {origin:?}: expected '*' or an origin such as http://localhost:3000"));
    }
    Ok(())
}

fn write_json_response(stream: &mut TcpStream, status: &str, body: &str) {
    write_json_response_with_headers(stream, status, "", body);
}

fn write_json_response_with_headers(stream: &mut TcpStream, status: &str, headers: &str, body: &str) {
    let timing = metrics::server_timing();
    let timing = if timing.is_empty() { String::new() } else { format!("Server-Timing: {timing}\r\n") };
    let resp = format!(
        "HTTP/1.1 {status}\r\n{}{headers}Content-Type: application/json\r\nContent-Length: {}\r\nConnection: {}\r\n{timing}\r\n{body}",
        cors_headers(),
        body.len(),
        connection_header()
    );
    let _ = stream.write_all(resp.as_bytes());
    let _ = stream.flush();
}

fn write_text_response(stream: &mut TcpStream, status: &str, content_type: &str, body: &str) {
    let timing = metrics::server_timing();
    let timing = if timing.is_empty() { String::new() } else { format!("Server-Timing: {timing}\r\n") };
    let resp = format!(
        "HTTP/1.1 {status}\r\n{}Content-Type: {content_type}\r\nContent-Length: {}\r\nConnection: {}\r\n{timing}\r\n{body}",
        cors_headers(),
        body.len(),
        connection_header()
    );
    let _ = stream.write_all(resp.as_bytes());
    let _ = stream.flush();
}

fn write_cors_preflight(stream: &mut TcpStream) {
    let resp = format!(
        "HTTP/1.1 204 No Content\r\n{}Content-Length: 0\r\nConnection: {}\r\n\r\n",
        cors_headers(),
        connection_header()
    );
    let _ = stream.write_all(resp.as_bytes());
    let _ = stream.flush();
}

fn unix_seconds() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |elapsed| elapsed.as_secs())
}

pub fn format_sse_data(payload: &str) -> String {
    format!("data: {payload}\n\n")
}

/// Compares two byte strings in time that depends only on their lengths, never on
/// where they first differ: every byte is XOR-accumulated with no early exit.
pub fn constant_time_eq(a: &[u8], b: &[u8]) -> bool {
    let len = a.len().max(b.len());
    let mut diff = std::hint::black_box((a.len() ^ b.len()) as u64);
    for i in 0..len {
        let x = a.get(i).copied().unwrap_or(0);
        let y = b.get(i).copied().unwrap_or(0);
        diff = std::hint::black_box(diff | u64::from(x ^ y));
    }
    std::hint::black_box(diff) == 0
}

/// Accepts `x-api-key: <key>` or `Authorization: Bearer <key>`; always true without a key.
pub fn is_authorized(headers: &HashMap<String, String>, api_key: Option<&str>) -> bool {
    let Some(expected) = api_key else {
        return true;
    };
    let expected = expected.as_bytes();
    let by_header = headers
        .get("x-api-key")
        .is_some_and(|value| constant_time_eq(value.as_bytes(), expected));
    let by_bearer = headers.get("authorization").is_some_and(|auth| {
        auth.split_once(' ').is_some_and(|(scheme, token)| {
            scheme.eq_ignore_ascii_case("bearer") & constant_time_eq(token.trim().as_bytes(), expected)
        })
    });
    by_header | by_bearer
}

fn client_disconnected(stream: &TcpStream) -> bool {
    let _ = stream.set_nonblocking(true);
    let mut buf = [0u8; 1];
    let disc = match stream.peek(&mut buf) {
        Ok(0) => true,
        Ok(_) => false,
        Err(ref e) if e.kind() == std::io::ErrorKind::WouldBlock => false,
        Err(_) => true,
    };
    let _ = stream.set_nonblocking(false);
    disc
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Protocol {
    OpenAi,
    Responses,
    Anthropic,
    CountTokens,
}

impl Protocol {
    /// Whether errors use OpenAI's envelope rather than Anthropic's.
    fn openai_errors(self) -> bool {
        matches!(self, Self::OpenAi | Self::Responses)
    }
}

pub fn serve_http(
    bind_addr: &str,
    backend: impl BatchInferenceBackend + Send + 'static,
) -> Result<(), String> {
    serve_http_with_config(bind_addr, backend, ServeConfig::default())
}

pub fn serve_http_with_config<B: BatchInferenceBackend + Send + 'static>(
    bind_addr: &str,
    backend: B,
    config: ServeConfig,
) -> Result<(), String> {
    config.sampling_defaults.validate()?;
    let listener =
        TcpListener::bind(bind_addr).map_err(|e| format!("failed to bind {bind_addr}: {e}"))?;
    serve_connections(listener.incoming(), backend, config)
}

struct ConnectionSlot(Arc<AtomicUsize>);

impl ConnectionSlot {
    fn acquire(active: &Arc<AtomicUsize>, limit: usize) -> Option<Self> {
        active
            .try_update(Ordering::Relaxed, Ordering::Relaxed, |count| {
                (count < limit).then_some(count.saturating_add(1))
            })
            .ok()?;
        Some(Self(Arc::clone(active)))
    }
}

impl Drop for ConnectionSlot {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::Relaxed);
    }
}

type PeerCounts = Arc<Mutex<HashMap<IpAddr, usize>>>;

struct PeerConnectionSlot {
    active: PeerCounts,
    ip: IpAddr,
}

impl PeerConnectionSlot {
    fn acquire(active: &PeerCounts, ip: IpAddr, limit: usize) -> Option<Self> {
        let mut counts = active.lock().unwrap();
        let count = counts.get(&ip).copied().unwrap_or(0);
        if count >= limit {
            return None;
        }
        counts.insert(ip, count + 1);
        Some(Self { active: Arc::clone(active), ip })
    }
}

impl Drop for PeerConnectionSlot {
    fn drop(&mut self) {
        let mut counts = self.active.lock().unwrap();
        let count = counts.get_mut(&self.ip).expect("active peer connection");
        *count -= 1;
        if *count == 0 {
            counts.remove(&self.ip);
        }
    }
}

fn reject_connection(
    mut stream: TcpStream,
    drains: &Arc<AtomicUsize>,
    cors: &str,
    message: &'static str,
) {
    let Some(slot) = ConnectionSlot::acquire(drains, MAX_REJECTION_DRAINS) else {
        return;
    };
    let cors = cors.to_owned();
    let _ = std::thread::Builder::new().spawn(move || {
        let _slot = slot;
        let _ = stream.set_write_timeout(Some(Duration::from_millis(100)));
        CORS_HEADERS.with(|headers| headers.replace(cors));
        write_openai_error(&mut stream, "503 Service Unavailable", "server_error", message);
        linger_close(&stream);
    });
}

/// Serves an externally supplied stream of accepted TCP connections.
pub fn serve_connections<B: BatchInferenceBackend + Send + 'static>(
    connections: impl IntoIterator<Item = std::io::Result<TcpStream>>,
    mut backend: B,
    config: ServeConfig,
) -> Result<(), String> {
    if let Some(origin) = config.cors_origin.as_deref() {
        validate_cors_origin(origin)?;
    }
    config.sampling_defaults.validate()?;
    if let Some(execution) = config.execution.as_deref() {
        validate_execution(execution)?;
    }
    let now = Instant::now();
    for (name, timeout) in [
        ("header timeout", config.header_timeout),
        ("first-byte timeout", config.first_byte_timeout),
        ("keep-alive timeout", config.keep_alive_timeout),
        ("body timeout", config.body_timeout(config.max_body_bytes)),
    ] {
        if now.checked_add(timeout).is_none() {
            return Err(format!("{name} is too large"));
        }
    }
    let policy = Arc::new(RequestPolicy::from_backend(&backend));
    let (queue, rx) = RequestQueue::new(config.max_queue.max(1));
    let metrics = Arc::new(ServerMetrics::new());
    metrics.monitor.set_engine(backend.solospec_loaded(), backend.max_seq_len());
    if let Some(meter) = power::take_energy_meter_override() {
        metrics.set_energy_meter(meter);
    }
    backend.set_prefill_counter(metrics.monitor.prefill_counter());
    backend.set_xray_active(metrics.xray.active_counter());
    metrics.xray.set_traced(backend.reports_xray());
    let worker_metrics = metrics.clone();
    std::thread::spawn(move || scheduler::run(backend, rx, &worker_metrics));
    if let Some(ready) = &config.on_listening {
        let _ = ready.send(monitor::LiveMonitor(metrics.monitor.clone()));
    }

    let config = Arc::new(config);
    let active = Arc::new(AtomicUsize::new(0));
    let peers = Arc::new(Mutex::new(HashMap::new()));
    let drains = Arc::new(AtomicUsize::new(0));
    let cors = response_header_block(&config);
    let mut accept_errors = 0u64;
    for stream in connections {
        let stream = match stream {
            Ok(stream) => stream,
            Err(error) => {
                // Errors such as EMFILE last until a connection closes. Do not spin meanwhile,
                // and do not fill the log.
                if accept_errors.is_multiple_of(200) {
                    eprintln!("bare-server: cannot accept a connection: {error}");
                }
                accept_errors += 1;
                std::thread::sleep(ACCEPT_BACKOFF);
                continue;
            }
        };
        accept_errors = 0;
        // Tokens are small writes. Do not let them wait for an acknowledgement.
        let _ = stream.set_nodelay(true);
        let Some(slot) = ConnectionSlot::acquire(&active, config.max_connections) else {
            reject_connection(stream, &drains, &cors, "connection limit reached");
            continue;
        };
        let Ok(peer) = stream.peer_addr() else {
            continue;
        };
        let ip = peer.ip().to_canonical();
        let peer_slot = if ip.is_loopback() {
            None
        } else {
            let Some(peer_slot) = PeerConnectionSlot::acquire(&peers, ip, config.max_connections_per_ip) else {
                reject_connection(stream, &drains, &cors, "per-IP connection limit reached");
                continue;
            };
            Some(peer_slot)
        };
        let policy = policy.clone();
        let config = config.clone();
        let queue = queue.clone();
        let metrics = metrics.clone();
        let _ = std::thread::Builder::new().spawn(move || {
            let _slot = slot;
            let _peer_slot = peer_slot;
            handle_connection::<B>(stream, &queue, &metrics, &config, &policy)
        });
    }
    Ok(())
}

/// `GET /xray/v1/stream`: events as they happen and a heartbeat after every idle second, until
/// the watcher leaves.
fn stream_xray(stream: &mut TcpStream, metrics: &ServerMetrics, model: &str) {
    let Some(events) = metrics.xray.subscribe() else {
        let message = "too many bare xray watchers";
        write_openai_error(stream, "429 Too Many Requests", "rate_limit_error", message);
        return;
    };
    let head = format!(
        "HTTP/1.1 200 OK\r\n{}Content-Type: text/event-stream\r\nCache-Control: no-store\r\n\
         X-Accel-Buffering: no\r\nConnection: close\r\n\r\n",
        cors_headers()
    );
    let mut event = xray::XrayEvent::Hello {
        instance_id: metrics.monitor.instance_id().to_owned(),
        model: model.to_owned(),
        gpu_power_mw: metrics.monitor.gpu_power_mw(),
    };
    if stream.write_all(head.as_bytes()).is_err() {
        return;
    }
    loop {
        let json = serde_json::to_string(&event).expect("X-Ray events are serializable");
        if stream.write_all(format_sse_data(&json).as_bytes()).is_err() || stream.flush().is_err() {
            return;
        }
        event = match events.recv_timeout(Duration::from_secs(1)) {
            Ok(event) => event,
            Err(mpsc::RecvTimeoutError::Timeout) if !client_disconnected(stream) => {
                xray::XrayEvent::Heartbeat {
                    ts_ms: metrics.monitor.now_ms(),
                    gpu_power_mw: metrics.monitor.gpu_power_mw(),
                }
            }
            Err(_) => return,
        };
    }
}

/// Backend settings shared by connection threads after the scheduler takes ownership.
struct RequestPolicy {
    catalog: ModelCatalog,
    multimodal_rejection: Option<&'static str>,
    ordered_chat: bool,
    validate: RequestValidator,
    validate_count: RequestValidator,
}

impl RequestPolicy {
    fn from_backend(backend: &impl BatchInferenceBackend) -> Self {
        let validate = backend.request_validator();
        Self {
            catalog: ModelCatalog::new(backend.model_id(), backend.listed_models()),
            multimodal_rejection: backend.multimodal_rejection(),
            ordered_chat: backend.uses_ordered_chat(),
            validate_count: backend.count_tokens_validator().unwrap_or_else(|| validate.clone()),
            validate,
        }
    }
}

const CHECKPOINT_HEADERS: &str = "Cache-Control: no-store\r\n";

#[derive(Clone, Copy, PartialEq, Eq)]
enum CheckpointRoute {
    List,
    Save,
    Restore,
    Verify,
    Unpin,
}

impl CheckpointRoute {
    fn lookup(method: &str, path: &str) -> Option<Self> {
        match (method, path) {
            ("GET", "/v1/bare/checkpoints") => Some(Self::List),
            ("POST", "/v1/bare/checkpoints") => Some(Self::Save),
            ("POST", "/v1/bare/checkpoints/restore") => Some(Self::Restore),
            ("POST", "/v1/bare/checkpoints/verify") => Some(Self::Verify),
            ("POST", "/v1/bare/checkpoints/unpin") => Some(Self::Unpin),
            _ => None,
        }
    }

    fn parse(self, body: &[u8]) -> Result<scheduler::CheckpointOp, serde_json::Error> {
        use scheduler::CheckpointOp;
        Ok(match self {
            Self::List => CheckpointOp::List,
            Self::Save => CheckpointOp::Save(serde_json::from_slice(body)?),
            Self::Restore => CheckpointOp::Restore(serde_json::from_slice(body)?),
            Self::Verify | Self::Unpin => {
                let checkpoints::SelectorCheckpointRequest { selector } = serde_json::from_slice(body)?;
                if self == Self::Verify {
                    CheckpointOp::Verify(selector)
                } else {
                    CheckpointOp::Unpin(selector)
                }
            }
        })
    }
}

fn checkpoint_response(
    route: CheckpointRoute,
    body: &[u8],
    queue: &RequestQueue,
) -> (&'static str, String) {
    use checkpoints::{validate_checkpoint_tag, CheckpointError, CheckpointSelectorDto::Tag};
    use scheduler::CheckpointOp;

    let op = match route.parse(body) {
        Ok(op) if route == CheckpointRoute::List || body.trim_ascii_start().starts_with(b"{") => op,
        _ => return (BAD_REQUEST, json!({"error":{"message":"invalid checkpoint request"}}).to_string()),
    };
    let validation = match &op {
        CheckpointOp::Save(req) => req.tag.as_deref().map_or(Ok(()), validate_checkpoint_tag),
        CheckpointOp::Restore(req) => match &req.selector {
            Tag(tag) => validate_checkpoint_tag(tag),
            _ => Ok(()),
        },
        CheckpointOp::Verify(Tag(tag)) | CheckpointOp::Unpin(Tag(tag)) => validate_checkpoint_tag(tag),
        _ => Ok(()),
    };
    match validation.and_then(|()| queue.checkpoint(op)) {
        Ok(reply) => {
            let status = if route == CheckpointRoute::Save { "201 Created" } else { "200 OK" };
            (status, serde_json::to_string(&reply).expect("serializable checkpoint reply"))
        }
        Err(error) => {
            let status = match &error {
                CheckpointError::Unsupported => "501 Not Implemented",
                CheckpointError::InvalidTag(_) => BAD_REQUEST,
                CheckpointError::NotFound(_) => "404 Not Found",
                CheckpointError::Incompatible(_) | CheckpointError::Busy(_) => "409 Conflict",
                CheckpointError::Integrity(_) => "422 Unprocessable Entity",
                CheckpointError::Io(_) => "500 Internal Server Error",
            };
            (status, json!({"error":error}).to_string())
        }
    }
}

fn read_post_body(
    reader: &mut BufReader<DeadlineReader<'_>>,
    head: &RequestHead,
    config: &ServeConfig,
) -> Result<Vec<u8>, HttpError> {
    // Keep any body bytes already buffered with the headers.
    let body_started = Instant::now();
    let body_deadline = body_started + config.body_timeout(head.content_len.min(config.max_body_bytes));
    let socket_reader = reader.get_mut();
    socket_reader.deadline = body_deadline;
    socket_reader.idle_timeout = Duration::from_secs(30);
    let body = if head.chunked {
        // The total size is unknown, so each announced chunk earns its own transfer time.
        read_chunked_body(reader, config.max_body_bytes, |reader, decoded| {
            reader.get_mut().deadline = body_started + config.body_timeout(decoded);
        })
    } else {
        read_request_body(reader, head.content_len, config.max_body_bytes)
    };
    match body {
        Ok(body) if !body.is_empty() && Instant::now() >= reader.get_ref().deadline => {
            Err(HttpError::new(REQUEST_TIMEOUT, "request body timed out"))
        }
        result => result,
    }
}

enum PostRoute {
    Completions,
    Chat,
    Responses,
    Messages { count_only: bool },
}

fn handle_connection<B: BatchInferenceBackend>(
    mut stream: TcpStream,
    queue: &Arc<RequestQueue>,
    metrics: &Arc<ServerMetrics>,
    config: &ServeConfig,
    policy: &RequestPolicy,
) {
    let catalog = &policy.catalog;
    let _ = stream.set_write_timeout(Some(Duration::from_secs(10)));
    CORS_HEADERS.with(|h| *h.borrow_mut() = response_header_block(config));
    let max_requests = config.max_requests_per_connection.max(1);
    // Read through a duplicated descriptor so the reader's borrow does not span
    // the response writes. One `BufReader` for the whole connection: bytes
    // pipelined behind a request body stay available for the next request.
    let Ok(read_stream) = stream.try_clone() else {
        write_openai_error(&mut stream, "500 Internal Server Error", "server_error", "cannot clone connection");
        return;
    };
    let mut reader = BufReader::new(DeadlineReader {
        stream: &read_stream,
        deadline: Instant::now(),
        idle_timeout: Duration::MAX,
    });

    for served in 0..max_requests {
        let first = served == 0;
        metrics::set_server_timing(String::new());
        set_keep_alive(false);
        let started = Instant::now();
        let header_deadline = started + config.header_timeout;
        let first_byte_deadline = started
            + if first {
                config.first_byte_timeout.min(config.header_timeout)
            } else {
                config.keep_alive_timeout.min(config.header_timeout)
            };
        {
            let socket_reader = reader.get_mut();
            socket_reader.deadline = first_byte_deadline;
            socket_reader.idle_timeout = if first { Duration::MAX } else { config.keep_alive_timeout };
        }
        // A timeout while waiting between requests closes the connection cleanly;
        // only the very first request answers 408.
        let got_first_byte = match reader.fill_buf().map(|buf| !buf.is_empty()) {
            Ok(true) => true,
            Ok(false) => break, // peer half-closed between requests
            Err(error) => {
                if !first {
                    break;
                }
                let error = request_read_error(error, "first request byte");
                write_openai_error(&mut stream, error.status, "invalid_request_error", &error.message);
                linger_close(&stream);
                return;
            }
        };
        debug_assert!(got_first_byte);
        reader.get_mut().deadline = header_deadline;
        let head = match read_request_head(&mut reader) {
            Ok(head) if Instant::now() < header_deadline => head,
            result => {
                let error = result.err().unwrap_or_else(|| {
                    HttpError::new(REQUEST_TIMEOUT, "request headers timed out")
                });
                write_openai_error(&mut stream, error.status, "invalid_request_error", &error.message);
                linger_close(&stream);
                return;
            }
        };

        // Every response carries at least parse/total stage timing; generation
        // paths replace it with the full breakdown before writing their body.
        let parse_ms = started.elapsed().as_secs_f64() * 1000.0;
        metrics::set_server_timing(
            RequestTimings { parse_ms, total_ms: parse_ms, ..Default::default() }.server_timing(),
        );
        let mut keep = config.keep_alive && head.wants_keep_alive() && served + 1 < max_requests;
        let checkpoint = CheckpointRoute::lookup(&head.method, &head.path);
        let is_post = (checkpoint.is_some() && head.method == "POST") || matches!(
            (head.method.as_str(), head.path.as_str()),
            (
                "POST",
                "/v1/completions" | "/v1/chat/completions" | "/v1/responses" | "/v1/messages"
                    | "/v1/messages/count_tokens"
            )
        );
        if !is_post && (head.content_len > 0 || head.chunked) {
            keep = false; // never reuse with body bytes we did not read
        }
        set_keep_alive(keep);

    let needs_auth = head.method != "OPTIONS"
        && (head.path.starts_with("/v1/")
            || matches!(head.path.as_str(), "/metrics" | monitor::MONITOR_PATH | xray::XRAY_STREAM_PATH));
    if needs_auth && !is_authorized(&head.headers, config.api_key.as_deref()) {
        set_keep_alive(false); // the body was not read; discard this connection
        let message = "invalid or missing API key";
        let body = if matches!(head.path.as_str(), "/v1/messages" | "/v1/messages/count_tokens") {
            anthropic::error("authentication_error", message)
        } else {
            json!({"error":{"message":message,"type":"authentication_error"}})
        };
        let headers = if checkpoint.is_some() { CHECKPOINT_HEADERS } else { "" };
        write_json_response_with_headers(&mut stream, "401 Unauthorized", headers, &body.to_string());
        linger_close(&stream);
        return;
    }

    if let Some(route) = checkpoint {
        let body = if is_post { read_post_body(&mut reader, &head, config) } else { Ok(Vec::new()) };
        let (status, response) = match body {
            Ok(body) => checkpoint_response(route, &body, queue),
            Err(error) => (error.status, json!({"error":{"message":error.message}}).to_string()),
        };
        keep &= status.starts_with('2');
        set_keep_alive(keep);
        write_json_response_with_headers(&mut stream, status, CHECKPOINT_HEADERS, &response);
        if keep {
            continue;
        }
        linger_close(&stream);
        return;
    }

    let route = match (head.method.as_str(), head.path.as_str()) {
        ("POST", "/v1/completions") => PostRoute::Completions,
        ("POST", "/v1/chat/completions") => PostRoute::Chat,
        ("POST", "/v1/responses") => PostRoute::Responses,
        ("POST", "/v1/messages" | "/v1/messages/count_tokens") => PostRoute::Messages {
            count_only: head.path.ends_with("/count_tokens"),
        },
        (method, path) => {
            match (method, path) {
                ("OPTIONS", _) if config.cors_origin.is_some() => write_cors_preflight(&mut stream),
                ("OPTIONS", _) => write_openai_error(
                    &mut stream,
                    "405 Method Not Allowed",
                    "invalid_request_error",
                    "CORS is not enabled on this server",
                ),
                ("GET", "/health") => write_json_response(&mut stream, "200 OK", r#"{"status":"ok"}"#),
                ("GET", "/metrics") => write_text_response(
                    &mut stream, "200 OK", metrics::METRICS_CONTENT_TYPE, &metrics.render(),
                ),
                ("GET", monitor::MONITOR_PATH) => {
                    let snapshot = metrics.monitor.snapshot(&catalog.model_id);
                    let body = serde_json::to_string(&snapshot)
                        .expect("monitor snapshot is serializable");
                    write_json_response_with_headers(
                        &mut stream, "200 OK", "Cache-Control: no-store\r\n", &body,
                    );
                }
                ("GET", xray::XRAY_STREAM_PATH) => {
                    keep = false; // the stream ends with the connection
                    set_keep_alive(false);
                    stream_xray(&mut stream, metrics, &catalog.model_id);
                }
                ("GET", "/v1/models") => {
                    let mut models = catalog.models_json();
                    if let Some(effort) = B::default_reasoning_effort() {
                        models["default_reasoning_effort"] = json!(effort);
                    }
                    if !config.sampling_defaults.is_empty() {
                        models["default_sampling"] = config.sampling_defaults.to_json();
                    }
                    write_json_response(&mut stream, "200 OK", &models.to_string());
                }
                _ => write_json_response(&mut stream, "404 Not Found", r#"{"error":"not found"}"#),
            }
            if keep {
                continue;
            }
            linger_close(&stream);
            return;
        }
    };

    let body = match read_post_body(&mut reader, &head, config) {
        Ok(body) => body,
        Err(error) => {
            set_keep_alive(false);
            write_openai_error(&mut stream, error.status, "invalid_request_error", &error.message);
            linger_close(&stream);
            return;
        }
    };
    let parse_done = Instant::now();
    let streamed: bool;

    let Some(slot) = queue.try_reserve() else {
        set_keep_alive(false); // returning closes the connection
        // Admission now precedes parsing, so no BatchRequest exists to record the rejection.
        if !matches!(route, PostRoute::Messages { count_only: true }) {
            metrics.monitor.request(1, Arc::default()).reject();
        }
        if !matches!(route, PostRoute::Messages { .. }) {
            write_openai_error(&mut stream, "429 Too Many Requests", "rate_limit_error", "request queue full");
        } else {
            write_json_response(&mut stream, "429 Too Many Requests", &anthropic::error("rate_limit_error", "request queue full").to_string());
        }
        return;
    };
    match route {
        PostRoute::Completions => {
            let (mut parsed, max_tokens, sampling) = match parse_completion_request(&body, &config.sampling_defaults) {
                Ok(v) => v,
                Err(e) => {
                    set_keep_alive(false);
                    write_openai_error(&mut stream, "400 Bad Request", "invalid_request_error", &e);
                    return;
                }
            };
            if let Err(e) = validate_choices(parsed.n, parsed.stream, sampling.temperature) {
                set_keep_alive(false);
                write_openai_error(&mut stream, "400 Bad Request", "invalid_request_error", &e);
                return;
            }
            let (prompt, prompt_ids) = match parsed.prompt {
                CompletionPrompt::Text(text) => (text, None),
                CompletionPrompt::TokenIds(ids) => (String::new(), Some(ids)),
            };
            let stop = match parse_stop_sequences(parsed.stop, B::strict_text_api()) {
                Ok(stop) => stop,
                Err(e) => {
                    set_keep_alive(false);
                    write_openai_error(&mut stream, "400 Bad Request", "invalid_request_error", &e);
                    return;
                }
            };
            // Legacy backends have always ignored the chat-only name on this route.
            let alias = parsed.extra.remove("max_completion_tokens");
            let max_tokens = if B::strict_text_api() {
                match completion_budget(parsed.max_tokens.as_ref(), alias.as_ref()) {
                Ok(n) => n,
                Err(e) => {
                    set_keep_alive(false);
                    write_openai_error(&mut stream, "400 Bad Request", "invalid_request_error", &e);
                    return;
                }
            }
            } else { max_tokens };
            let streaming = Streaming::openai(parsed.stream, &mut parsed.extra);
            let params = GenerateParams {
                requested_model: parsed.model,
                prompt,
                prompt_ids,
                unsupported_options: unsupported_options(parsed.extra),
                messages: Vec::new(),
                tools: None,
                tool_choice: None,
                is_chat: false,
                max_tokens,
                temperature: sampling.temperature,
                top_p: sampling.top_p,
                top_k: sampling.top_k,
                min_p: sampling.min_p,
                presence_penalty: sampling.presence_penalty,
                repetition_penalty: sampling.repetition_penalty,
                seed: parsed.seed,
                stop,
                reasoning_effort: 0.0,
                image_urls: Vec::new(),
                response_format: ResponseFormat::Text,
                refusal_guard: true,
                choice_index: 0,
                choice_count: parsed.n,
                retain_prompt: true,
            };
            streamed = parsed.stream;
            if streamed {
                set_keep_alive(false); // SSE framing has no Content-Length
            }
            let Some(model_id) = preflight_model(&mut stream, catalog, &params, Protocol::OpenAi) else { return };
            deliver::<B>(
                &mut stream,
                slot,
                metrics,
                &model_id,
                &policy.validate,
                params,
                None,
                Protocol::OpenAi,
                streaming,
                &Value::Null,
                started,
                parse_done,
            );
        }
        PostRoute::Chat => {
            let parsed = reject_visual_request(&body, policy.multimodal_rejection)
                .and_then(|()| parse_chat_request_with_defaults::<B>(&body, &config.sampling_defaults))
                .and_then(|(params, streaming)| {
                    let wire = policy.ordered_chat
                        .then(|| WireChat::openai(&body, &params))
                        .transpose()?;
                    Ok((params, streaming, wire))
                });
            let (params, streaming, wire) = match parsed {
                Ok(v) => v,
                Err(e) => {
                    set_keep_alive(false);
                    write_json_response(
                        &mut stream,
                        "400 Bad Request",
                        &json!({"error": {"message": e, "type": "invalid_request_error"}}).to_string(),
                    );
                    return;
                }
            };
            streamed = streaming.enabled;
            if streamed {
                set_keep_alive(false);
            }
            let Some(model_id) = preflight_model(&mut stream, catalog, &params, Protocol::OpenAi) else { return };
            deliver::<B>(
                &mut stream,
                slot,
                metrics,
                &model_id,
                &policy.validate,
                params,
                wire,
                Protocol::OpenAi,
                streaming,
                &Value::Null,
                started,
                parse_done,
            );
        }
        PostRoute::Responses => {
            let parsed = reject_visual_request(&body, policy.multimodal_rejection)
                .and_then(|()| responses::parse_with_effort(
                    &body, B::strict_text_api(), B::default_reasoning_effort().unwrap_or(0.9),
                    &config.sampling_defaults,
                ))
                .and_then(|parsed| {
                    B::validate_response_format(&parsed.params.response_format)
                        .map_err(|e| format!("invalid text.format: {e}"))?;
                    let wire = policy.ordered_chat
                        .then(|| responses::wire_chat(&body, &parsed.params))
                        .transpose()?;
                    Ok((parsed, wire))
                });
            let (parsed, wire) = match parsed {
                Ok(parsed) => parsed,
                Err(error) => {
                    set_keep_alive(false); // returning closes the connection
                    write_openai_error(&mut stream, "400 Bad Request", "invalid_request_error", &error);
                    return;
                }
            };
            streamed = parsed.stream;
            if streamed {
                set_keep_alive(false);
            }
            let Some(model_id) = preflight_model(&mut stream, catalog, &parsed.params, Protocol::Responses) else { return };
            deliver::<B>(
                &mut stream,
                slot,
                metrics,
                &model_id,
                &policy.validate,
                parsed.params,
                wire,
                Protocol::Responses,
                Streaming { enabled: parsed.stream, include_usage: None },
                &parsed.echo,
                started,
                parse_done,
            );
        }
        PostRoute::Messages { count_only } => {
            let parsed = match reject_visual_request(&body, policy.multimodal_rejection)
                .and_then(|()| anthropic::parse_with_effort(
                    &body, count_only, B::strict_text_api(), B::default_reasoning_effort().unwrap_or(0.0),
                    &config.sampling_defaults,
                ))
                .and_then(|parsed| {
                    B::validate_response_format(&parsed.params.response_format)?;
                    let wire = policy.ordered_chat
                        .then(|| anthropic::wire_chat(&body, &parsed.params))
                        .transpose()?;
                    Ok((parsed, wire))
                }) {
                Ok(parsed) => parsed,
                Err(error) => {
                    set_keep_alive(false);
                    write_json_response(
                        &mut stream, "400 Bad Request",
                        &anthropic::error("invalid_request_error", &error).to_string(),
                    );
                    return;
                }
            };
            let (parsed, wire) = parsed;
            let protocol = if count_only {
                Protocol::CountTokens
            } else {
                Protocol::Anthropic
            };
            streamed = parsed.stream;
            if streamed {
                set_keep_alive(false);
            }
            let Some(model_id) = preflight_model(&mut stream, catalog, &parsed.params, protocol) else { return };
            deliver::<B>(
                &mut stream,
                slot,
                metrics,
                &model_id,
                if count_only { &policy.validate_count } else { &policy.validate },
                parsed.params,
                wire,
                protocol,
                Streaming { enabled: parsed.stream, include_usage: None },
                &Value::Null,
                started,
                parse_done,
            );
        }
    }

        // Streaming and `Connection: close` responses end the connection; a fully
        // read non-streaming response on a persistent socket serves the next one.
        if streamed || !keep {
            break;
        }
    }
}

/// After rejecting a request whose bytes were not all read, half-close and discard a
/// bounded amount of what the client is still sending, so the kernel does not reset
/// the connection and destroy the error response before the client reads it.
fn linger_close(stream: &TcpStream) {
    let _ = stream.shutdown(std::net::Shutdown::Write);
    let deadline = Instant::now() + Duration::from_millis(250);
    let mut drain = DeadlineReader { stream, deadline, idle_timeout: Duration::MAX }.take(1 << 20);
    let _ = std::io::copy(&mut drain, &mut std::io::sink());
}

fn write_openai_error(stream: &mut TcpStream, status: &str, kind: &str, message: &str) {
    write_json_response(stream, status, &json!({"error":{"type":kind,"message":message}}).to_string());
}

/// Writes the protocol's `404 Not Found` body for an unknown `"model"`.
fn write_model_not_found(stream: &mut TcpStream, protocol: Protocol, error: &str) {
    let message = model_not_found_message(error);
    if protocol.openai_errors() {
        let body = json!({"error":{"type":"model_not_found","code":"model_not_found","message":message}});
        write_json_response(stream, "404 Not Found", &body.to_string());
    } else {
        write_json_response(stream, "404 Not Found", &anthropic::error("not_found_error", message).to_string());
    }
}

/// Resolves the request's `"model"` before anything is queued or written, answering 404
/// for unknown names. Returns the canonical model ID to echo in the response.
fn preflight_model(
    stream: &mut TcpStream,
    catalog: &ModelCatalog,
    params: &GenerateParams,
    protocol: Protocol,
) -> Option<String> {
    match catalog.resolve(params.requested_model.as_deref()) {
        Ok(model) => Some(model),
        Err(e) => {
            set_keep_alive(false); // the caller closes the connection
            write_model_not_found(stream, protocol, &e);
            None
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn deliver<B: BatchInferenceBackend>(
    stream: &mut TcpStream,
    slot: QueueSlot,
    metrics: &Arc<ServerMetrics>,
    model_id: &str,
    validate: &RequestValidator,
    mut params: GenerateParams,
    mut wire: Option<WireChat>,
    protocol: Protocol,
    streaming: Streaming,
    // Request settings repeated on Responses API objects; null for other protocols.
    echo: &Value,
    started: Instant,
    parse_done: Instant,
) {
    let count_only = protocol == Protocol::CountTokens;
    let guard = if !count_only && params.refusal_guard {
        refusal_guard::evaluate(&params.messages)
    } else {
        refusal_guard::Action::Continue
    };
    // Strict text templates only take leading system messages and may cache prompt IDs
    // during validation, so the reminder joins the last turn before that. Others get
    // a system message at the end, and ordered backends also append it to the wire below.
    let inline = B::strict_text_api() && wire.is_none();
    if let refusal_guard::Action::Nudge(reminder) = &guard {
        if inline {
            refusal_guard::insert_reminder(&mut params.messages, reminder);
        }
    }
    if let Err(message) = reject_unsupported::<B>(&params).and_then(|()| validate(&mut params)) {
        if protocol.openai_errors() {
            write_openai_error(stream, "400 Bad Request", "invalid_request_error", &message);
        } else {
            write_json_response(stream, "400 Bad Request", &anthropic::error("invalid_request_error", &message).to_string());
        }
        return;
    }
    let guard_reply = match guard {
        refusal_guard::Action::Continue => None,
        refusal_guard::Action::Nudge(reminder) => {
            metrics.record_refusal_guard(false);
            if !inline {
                let message = json!({"role":"system","content":reminder});
                if let Some(wire) = &mut wire {
                    wire.append_message(&message);
                }
                params.messages.push(message);
            }
            None
        }
        refusal_guard::Action::Stop(text) => {
            metrics.record_refusal_guard(true);
            Some(text)
        }
    };
    let choices = params.choice_count;
    let (mut job, connection) = BatchRequest::channel(params, choices, count_only, metrics.clone());
    let timing = RequestTiming::new(started, parse_done, connection.stamps());
    job.wire = wire;
    let is_chat = job.params.is_chat;
    let thinking = job.params.reasoning_effort > 0.0;
    if let Some(text) = guard_reply {
        drop(slot);
        for index in 0..choices {
            job.event(index, StreamEvent::Start { prompt_tokens: 0, cached_tokens: 0 });
            job.event(index, StreamEvent::Content(text.clone()));
            job.finish(index, Ok(GenerateStats { finish_reason: "stop".into(), ..Default::default() }));
        }
    } else if !slot.enqueue(job) {
        let status = "503 Service Unavailable";
        let message = "inference worker unavailable";
        if protocol.openai_errors() {
            write_openai_error(stream, status, "server_error", message);
        } else {
            write_json_response(stream, status, &anthropic::error("api_error", message).to_string());
        }
        return;
    }
    let rx = &connection.receiver;
    // Each connection echoes its own job's resolved model (never another batch member's):
    // the scheduler records it when it admits the job, before the job's first event.
    let model = connection.echo(model_id);
    match protocol {
        Protocol::Anthropic if !streaming.enabled => {
            // Nothing is written before the reply is complete, so wait for the first chunk:
            // by then the worker has resolved this job's model.
            let first = scheduler::receive(stream, rx);
            anthropic::generate(
                stream, model.get(), thinking, false, ResponseEvents::with_first(rx, first), &timing,
            )
        }
        // SSE headers go out immediately; `message_start` carries this request's model as
        // resolved so far (the worker's value once admitted, else the identical pre-flight).
        Protocol::Anthropic => anthropic::generate(
            stream, model.get(), thinking, true, ResponseEvents::new(rx), &timing,
        ),
        Protocol::OpenAi => handle_generation(
            stream, model, is_chat, streaming, choices, rx, B::strict_text_api(), &timing,
        ),
        Protocol::Responses => responses::generate(
            stream, model, thinking, streaming.enabled, ResponseEvents::new(rx), echo, &timing,
        ),
        Protocol::CountTokens => {
            let Some(ServerChunk::Count(res)) = scheduler::receive(stream, rx) else { return };
            let (status, body) = match res {
                Ok(input_tokens) => ("200 OK", json!({"input_tokens":input_tokens})),
                Err(e) if is_model_not_found(&e) => {
                    ("404 Not Found", anthropic::error("not_found_error", model_not_found_message(&e)))
                }
                Err(e) => ("400 Bad Request", anthropic::error("invalid_request_error", &e)),
            };
            timing.set_header();
            write_json_response(stream, status, &body.to_string());
        }
    }
    timing.record(metrics);
}

#[allow(clippy::too_many_arguments)]
fn handle_generation(
    stream: &mut TcpStream,
    model: scheduler::ModelEcho<'_>,
    is_chat: bool,
    streaming: Streaming,
    choices: usize,
    rx: &mpsc::Receiver<ServerChunk>,
    completion_summary: bool,
    timing: &RequestTiming,
) {
    static NEXT_REQUEST: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
    let ordinal = NEXT_REQUEST.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let id = format!("{}-{ordinal}", if is_chat { "bare-chat" } else { "bare-cmpl" });
    let created = unix_seconds();
    if streaming.enabled {
        let hdr = format!(
            "HTTP/1.1 200 OK\r\n{}Content-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n",
            cors_headers()
        );
        if stream.write_all(hdr.as_bytes()).is_err() || stream.flush().is_err() {
            return;
        }
        let mut aborted = false;
        let mut has_tools = false;
        // Only the first delta names the role.
        let mut role_sent = false;
        // Live reasoning count, attached to the next chat delta so a client sees
        // the final count no later than the first content after the thinking block.
        let mut reasoning_tokens: Option<usize> = None;
        let res = ResponseEvents::new(rx).choice(stream, |stream, ev| {
            if let StreamEvent::ReasoningTokens(count) = ev {
                reasoning_tokens = Some(count);
                return true;
            }
            let mut payload = if is_chat {
                let mut delta = match ev {
                    StreamEvent::Start { .. }
                    | StreamEvent::OutputTokens(_)
                    | StreamEvent::PrefillTokens(_)
                    | StreamEvent::XrayDraft { .. }
                    | StreamEvent::XrayRound { .. }
                    | StreamEvent::ReasoningTokens(_) => return true,
                    StreamEvent::Reasoning(r) => json!({"reasoning_content": r}),
                    StreamEvent::Content(c) => json!({"content": c}),
                    StreamEvent::ToolCall {
                        index,
                        id,
                        name,
                        arguments,
                    } => {
                        has_tools = true;
                        json!({
                        "tool_calls": [{
                            "index": index,
                            "id": id,
                            "type": "function",
                            "function": {"name": name, "arguments": arguments}
                        }]
                        })
                    }
                };
                if let Some(count) = reasoning_tokens.take() {
                    delta["reasoning_tokens"] = json!(count);
                }
                if !std::mem::replace(&mut role_sent, true) {
                    delta["role"] = json!("assistant");
                }
                json!({
                    "id": id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": model.get(),
                    "choices": [{"index": 0, "delta": delta, "finish_reason": null}]
                })
            } else {
                let txt = match ev {
                    StreamEvent::Content(c) | StreamEvent::Reasoning(c) => c,
                    StreamEvent::ToolCall { .. } | StreamEvent::Start { .. }
                    | StreamEvent::OutputTokens(_) | StreamEvent::PrefillTokens(_)
                    | StreamEvent::XrayDraft { .. } | StreamEvent::XrayRound { .. }
                    | StreamEvent::ReasoningTokens(_) => String::new(),
                };
                if txt.is_empty() {
                    return true;
                }
                json!({
                    "id": id,
                    "object": "text_completion",
                    "created": created,
                    "model": model.get(),
                    "choices": [{"index": 0, "text": txt, "finish_reason": null}]
                })
            };
            if streaming.include_usage == Some(true) {
                payload["usage"] = Value::Null;
            }
            let sse = format_sse_data(&payload.to_string());
            if stream.write_all(sse.as_bytes()).is_err() || stream.flush().is_err() {
                aborted = true;
                return false;
            }
            true
        });

        if !aborted {
            let (stats, energy) = match res {
                Ok(finished) => finished,
                Err(e) => {
                    let payload = if is_model_not_found(&e) {
                        json!({"error": {"message": model_not_found_message(&e), "type": "model_not_found", "code": "model_not_found"}})
                    } else {
                        json!({"error": {"message": e, "type": "server_error"}})
                    }
                    .to_string();
                    let end = format_sse_data(&payload) + &format_sse_data("[DONE]");
                    let _ = stream.write_all(end.as_bytes());
                    let _ = stream.flush();
                    return;
                }
            };
            let mut end = String::new();
            if is_chat || completion_summary || streaming.include_usage.is_some() {
                let finish = if has_tools {
                    "tool_calls"
                } else if stats.finish_reason.is_empty() {
                    "stop"
                } else {
                    &stats.finish_reason
                };
                let mut usage = json!({
                    "prompt_tokens": stats.prompt_tokens,
                    "prompt_tokens_details": {"cached_tokens": stats.cached_tokens},
                    "completion_tokens": stats.completion_tokens,
                    "total_tokens": stats.prompt_tokens + stats.completion_tokens
                });
                add_reasoning_tokens(&mut usage, stats.reasoning_tokens);
                add_generation_metrics(&mut usage, &stats, energy.as_ref());
                let (object, choice) = if is_chat {
                    ("chat.completion.chunk", json!({"index":0,"delta":if role_sent { json!({}) } else { json!({"role":"assistant"}) },"finish_reason":finish}))
                } else {
                    ("text_completion", json!({"index":0,"text":"","finish_reason":finish}))
                };
                let mut end_payload = json!({"id":id,"object":object,"created":created,"model":model.get(),"choices":[choice]});
                if streaming.include_usage == Some(true) {
                    end_payload["usage"] = Value::Null;
                    end.push_str(&format_sse_data(&end_payload.to_string()));
                    end_payload["choices"] = json!([]);
                }
                if streaming.include_usage != Some(false) {
                    end_payload["usage"] = usage;
                }
                end.push_str(&format_sse_data(&end_payload.to_string()));
            }
            end.push_str(&format_sse_data("[DONE]"));
            let _ = stream.write_all(end.as_bytes());
            let _ = stream.flush();
        }
    } else {
        #[derive(Default)]
        struct Choice {
            text: String,
            reasoning: String,
            calls: Vec<Value>,
            finish: String,
        }
        let mut output: Vec<Choice> = (0..choices).map(|_| Choice::default()).collect();
        let (mut prompt, mut completion, mut cached, mut finished) = (0, 0, 0, 0);
        // Summed over choices; reported only when every choice counted exactly.
        let mut reasoning = Some(0usize);
        let mut single_stats: Option<GenerateStats> = None;
        let mut solospec: Option<SoloSpecStats> = None;
        let mut single_energy: Option<scheduler::DecodeGpuEnergy> = None;
        while finished < choices {
            match scheduler::receive(stream, rx) {
                Some(ServerChunk::Event(index, event)) if index < choices => {
                    let choice = &mut output[index];
                    match event {
                        StreamEvent::Start { .. }
                        | StreamEvent::OutputTokens(_)
                        | StreamEvent::PrefillTokens(_)
                        | StreamEvent::XrayDraft { .. }
                        | StreamEvent::XrayRound { .. }
                        | StreamEvent::ReasoningTokens(_) => {}
                        StreamEvent::Reasoning(r) => choice.reasoning.push_str(&r),
                        StreamEvent::Content(c) => choice.text.push_str(&c),
                        StreamEvent::ToolCall { id, name, arguments, .. } => {
                            choice.calls.push(json!({"id":id,"type":"function",
                                "function":{"name":name,"arguments":arguments}}));
                        }
                    }
                }
                Some(ServerChunk::Finished(index, Ok(stats), energy)) if index < choices && output[index].finish.is_empty() => {
                    let choice = &mut output[index];
                    choice.finish = if !choice.calls.is_empty() {
                        "tool_calls".into()
                    } else if !stats.finish_reason.is_empty() {
                        stats.finish_reason.clone()
                    } else {
                        "stop".into()
                    };
                    prompt += stats.prompt_tokens;
                    cached += stats.cached_tokens;
                    completion += stats.completion_tokens;
                    reasoning = reasoning.zip(stats.reasoning_tokens).map(|(sum, n)| sum + n);
                    if choices == 1 {
                        single_energy = energy;
                        single_stats = Some(stats);
                    } else if let Some(counts) = stats.solospec {
                        solospec = Some(solospec.map_or(counts, |prev| prev.combine(counts)));
                    }
                    finished += 1;
                }
                Some(ServerChunk::Finished(_, Err(e), _)) => {
                    if is_model_not_found(&e) {
                        write_model_not_found(stream, Protocol::OpenAi, &e);
                    } else {
                        write_openai_error(stream, "500 Internal Server Error", "server_error", &e);
                    }
                    return;
                }
                _ => {
                    if !client_disconnected(stream) {
                        write_openai_error(stream, "500 Internal Server Error", "server_error", "incomplete inference response");
                    }
                    return;
                }
            }
        }
        let output: Vec<_> = output.into_iter().enumerate().map(|(index, c)| {
            if !is_chat {
                return json!({"index":index,"text":c.text,"finish_reason":c.finish});
            }
            let content = if c.text.is_empty() && !c.calls.is_empty() { Value::Null } else { Value::String(c.text) };
            let mut msg = json!({"role":"assistant","content":content});
            if !c.reasoning.is_empty() {
                msg["reasoning_content"] = json!(c.reasoning);
            }
            if !c.calls.is_empty() {
                msg["tool_calls"] = json!(c.calls);
            }
            json!({"index":index,"message":msg,"finish_reason":c.finish})
        }).collect();
        let mut usage = json!({"prompt_tokens":prompt,
            "prompt_tokens_details":{"cached_tokens":cached},
            "completion_tokens":completion,"total_tokens":prompt+completion});
        if is_chat {
            add_reasoning_tokens(&mut usage, reasoning);
        }
        if let Some(s) = single_stats.as_ref() {
            add_generation_metrics(&mut usage, s, single_energy.as_ref());
        } else if let Some(counts) = solospec {
            usage["solospec"] = json!(counts);
        }
        let body = json!({"id":id,"object":if is_chat { "chat.completion" } else { "text_completion" },
            "created":created,"model":model.get(),"choices":output,"usage":usage});
        timing.set_header();
        write_json_response(stream, "200 OK", &body.to_string());
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn extracts_chat_prompt_and_formats_sse() {
        let msgs = vec![
            json!({"role": "system", "content": "Be brief."}),
            json!({"role": "user", "content": "Hi"}),
        ];
        let (sys, usr) = extract_chat_prompt(&msgs).unwrap();
        assert_eq!(sys.as_deref(), Some("Be brief."));
        assert_eq!(usr, "Hi");
        assert_eq!(format_sse_data("[DONE]"), "data: [DONE]\n\n");
    }

    #[test]
    fn auth_and_effort_parsing_work() {
        let mut hdrs = HashMap::new();
        assert!(is_authorized(&hdrs, None));
        assert!(!is_authorized(&hdrs, Some("secret")));
        hdrs.insert(String::from("authorization"), String::from("Bearer secret"));
        assert!(is_authorized(&hdrs, Some("secret")));
        assert!(!is_authorized(&hdrs, Some("other")));

        assert_eq!(parse_effort(None).unwrap(), 0.9);
        assert_eq!(parse_effort(Some(&json!("low"))).unwrap(), 0.2);
        assert_eq!(parse_effort(Some(&json!(0.5))).unwrap(), 0.5);
        assert!(parse_effort(Some(&json!(1.5))).is_err());
    }

    struct StructuredFixture {
        fail: bool,
    }

    impl InferenceBackend for StructuredFixture {
        fn model_id(&self) -> &str {
            "fixture"
        }

        fn validate_response_format(format: &ResponseFormat) -> Result<(), String> {
            if let ResponseFormat::JsonSchema(schema) = format {
                if schema["type"] != "object" {
                    return Err("fixture expects an object schema".into());
                }
            }
            Ok(())
        }

        fn generate_stream(
            &mut self,
            params: &GenerateParams,
            on_event: &mut dyn FnMut(StreamEvent) -> bool,
        ) -> Result<GenerateStats, String> {
            assert!(params.response_format.is_structured());
            on_event(StreamEvent::Reasoning("private calculation".into()));
            if self.fail {
                return Err("grammar exhausted".into());
            }
            on_event(StreamEvent::Content("{\"ok\":".into()));
            on_event(StreamEvent::Content("true}".into()));
            Ok(GenerateStats {
                prompt_tokens: 9,
                cached_tokens: 5,
                completion_tokens: 4,
                finish_reason: "stop".into(),
                ..Default::default()
            })
        }
    }

    fn chat_body(format: Value, stream: bool) -> Value {
        json!({
            "messages": [{"role":"user","content":"Return JSON."}],
            "response_format":format,
            "stream":stream
        })
    }

    #[test]
    fn chat_completion_token_limit_prefers_the_modern_field() {
        for (mut body, expected) in [
            (json!({"max_completion_tokens": 4096}), 4096),
            (json!({"max_tokens": 1024}), 1024),
            (json!({"max_completion_tokens": 4096, "max_tokens": 1024}), 4096),
            (json!({"max_completion_tokens": null, "max_tokens": 1024}), 1024),
            (json!({"max_completion_tokens": 4096, "max_tokens": null}), 4096),
            (json!({"max_completion_tokens": null, "max_tokens": null}), 32_768),
            (json!({"max_tokens": null}), 32_768),
            (json!({}), 32_768),
        ] {
            body["messages"] = json!([{"role":"user","content":"Hello"}]);
            let (params, _) =
                parse_chat_request::<StructuredFixture>(body.to_string().as_bytes()).unwrap();
            assert_eq!(params.max_tokens, expected, "{body}");
        }
    }

    #[test]
    fn parses_response_format_and_rejects_bad_envelopes_and_schemas() {
        for stream in [false, true] {
            let spec = json!({
                "type":"json_schema",
                "json_schema":{"name":"result_1","description":"example","strict":true,"schema":{"type":"object"}}
            });
            let body = chat_body(spec, stream).to_string();
            let (params, parsed_stream) =
                parse_chat_request::<StructuredFixture>(body.as_bytes()).unwrap();
            assert_eq!(parsed_stream.enabled, stream);
            assert_eq!(params.prompt, "Return JSON.");
            assert_eq!(
                params.response_format,
                ResponseFormat::JsonSchema(json!({"type":"object"}))
            );
        }

        for format in [
            Value::Null,
            json!("json_object"),
            json!({}),
            json!({"type":"csv"}),
            json!({"type":"json_object","json_schema":{}}),
            json!({"type":"json_schema"}),
            json!({"type":"json_schema","json_schema":{"schema":{}}}),
            json!({"type":"json_schema","json_schema":{"name":"with space","schema":{}}}),
            json!({"type":"json_schema","json_schema":{"name":"x","schema":[]}}),
            json!({"type":"json_schema","json_schema":{"name":"x","schema":{"type":"object"},"strict":"true"}}),
            json!({"type":"json_schema","json_schema":{"name":"x","schema":{"type":"typo"}}}),
        ] {
            for stream in [false, true] {
                assert!(
                    parse_chat_request::<StructuredFixture>(
                        chat_body(format.clone(), stream).to_string().as_bytes()
                    )
                    .is_err(),
                    "{format}"
                );
            }
        }

        let mut body = chat_body(json!({"type":"json_object"}), false);
        assert_eq!(
            parse_chat_request::<StructuredFixture>(body.to_string().as_bytes())
                .unwrap()
                .0
                .response_format,
            ResponseFormat::JsonObject
        );
        body["stop"] = json!("}");
        assert!(parse_chat_request::<StructuredFixture>(body.to_string().as_bytes()).is_err());
        body["response_format"] = json!({"type":"text"});
        assert_eq!(
            parse_chat_request::<StructuredFixture>(body.to_string().as_bytes())
                .unwrap()
                .0
                .response_format,
            ResponseFormat::Text
        );
        body.as_object_mut().unwrap().remove("response_format");
        assert_eq!(
            parse_chat_request::<StructuredFixture>(body.to_string().as_bytes())
                .unwrap()
                .0
                .response_format,
            ResponseFormat::Text
        );
    }

    #[test]
    fn non_streaming_openai_requests_retain_prompt() {
        for (path, body) in [
            ("/v1/completions", json!({"prompt": "Hi", "stream": false})),
            (
                "/v1/chat/completions",
                json!({"messages": [{"role": "user", "content": "Hi"}], "stream": false}),
            ),
        ] {
            let listener = TcpListener::bind("127.0.0.1:0").unwrap();
            let mut client = TcpStream::connect(listener.local_addr().unwrap()).unwrap();
            let (socket, _) = listener.accept().unwrap();
            let body = body.to_string();
            write!(
                client,
                "POST {path} HTTP/1.1\r\nConnection: close\r\nContent-Length: {}\r\n\r\n{body}",
                body.len()
            )
            .unwrap();

            let (queue, rx) = RequestQueue::new(1);
            let handler = std::thread::spawn(move || {
                handle_connection::<StructuredFixture>(
                    socket,
                    &queue,
                    &Arc::new(ServerMetrics::new()),
                    &ServeConfig::default(),
                    &RequestPolicy::from_backend(&StructuredFixture { fail: false }),
                );
            });
            let scheduler::Work::Generate(queued) = rx.recv_timeout(Duration::from_secs(5)).unwrap() else {
                panic!("expected generation");
            };
            let job = queued.take().unwrap();
            let retain_prompt = job.params.retain_prompt;
            drop(job);
            handler.join().unwrap();
            assert!(retain_prompt, "{path} should retain the prompt");
        }
    }

    fn fixture_http_response(body: Value, fail: bool) -> String {
        wire_response("/v1/chat/completions", body, StructuredFixture { fail })
    }

    fn wire_response(path: &str, body: Value, backend: impl InferenceBackend + Send + 'static) -> String {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let mut client = TcpStream::connect(listener.local_addr().unwrap()).unwrap();
        client
            .set_read_timeout(Some(std::time::Duration::from_secs(5)))
            .unwrap();
        let (socket, _) = listener.accept().unwrap();
        let body = body.to_string();
        write!(client, "POST {path} HTTP/1.1\r\nConnection: close\r\nContent-Length: {}\r\n\r\n{body}", body.len()).unwrap();
        serve_connections([Ok(socket)], backend, ServeConfig::default()).unwrap();
        let mut response = String::new();
        client.read_to_string(&mut response).unwrap();
        response
    }

    // Echo the parameters delivered to the worker, exercising the real HTTP parser
    // and both wire encoders without requiring a checkpoint or GPU.
    struct Echo;

    impl InferenceBackend for Echo {
        fn model_id(&self) -> &str { "echo" }

        fn count_tokens(&mut self, params: &GenerateParams) -> Result<usize, String> {
            Ok(params.messages.len())
        }

        fn generate_stream(&mut self, params: &GenerateParams, event: &mut dyn FnMut(StreamEvent) -> bool) -> Result<GenerateStats, String> {
            event(StreamEvent::Content(format!("effort={} stop={:?} budget={}", params.reasoning_effort, params.stop, params.max_tokens)));
            Ok(GenerateStats { completion_tokens: 1, finish_reason: "stop".into(), ..Default::default() })
        }
    }

    #[test]
    fn default_cancellable_generation_honors_cancellation() {
        use std::cell::Cell;

        struct TwoEvents;
        impl InferenceBackend for TwoEvents {
            fn model_id(&self) -> &str { "two-events" }
            fn generate_stream(
                &mut self,
                _params: &GenerateParams,
                event: &mut dyn FnMut(StreamEvent) -> bool,
            ) -> Result<GenerateStats, String> {
                event(StreamEvent::Content("first".into()));
                event(StreamEvent::Content("second".into()));
                Ok(GenerateStats::default())
            }
        }

        let cancelled = Cell::new(false);
        let mut seen = 0;
        TwoEvents
            .generate_cancellable(
                &GenerateParams::default(),
                &|| cancelled.get(),
                &mut |_| {
                    seen += 1;
                    cancelled.set(true);
                    true
                },
            )
            .unwrap();
        assert_eq!(seen, 1, "cancellation must be polled between events");
    }

    struct StrictEcho;

    impl InferenceBackend for StrictEcho {
        fn strict_text_api() -> bool { true }
        fn model_id(&self) -> &str { "strict-echo" }

        fn request_validator(&self) -> RequestValidator {
            let validate_text = text_prompt_validator();
            Arc::new(move |params| {
                if !params.unsupported_options.is_empty() {
                    return Err(format!("unsupported options: {:?}", params.unsupported_options));
                }
                validate_text(params)
            })
        }

        fn count_tokens(&mut self, params: &GenerateParams) -> Result<usize, String> {
            Echo.count_tokens(params)
        }

        fn generate_stream(&mut self, params: &GenerateParams, event: &mut dyn FnMut(StreamEvent) -> bool) -> Result<GenerateStats, String> {
            Echo.generate_stream(params, event)
        }
    }

    /// Counts the requests that reach it, and cannot call tools.
    struct Toolless(Arc<AtomicUsize>);

    impl InferenceBackend for Toolless {
        fn supports_tools() -> bool { false }
        fn model_id(&self) -> &str { "toolless" }
        fn count_tokens(&mut self, params: &GenerateParams) -> Result<usize, String> {
            Echo.count_tokens(params)
        }
        fn generate_stream(&mut self, params: &GenerateParams, event: &mut dyn FnMut(StreamEvent) -> bool) -> Result<GenerateStats, String> {
            self.0.fetch_add(1, Ordering::Relaxed);
            Echo.generate_stream(params, event)
        }
    }

    #[test]
    fn unsupported_options_are_http_400_and_harmless_ones_pass() {
        let user = json!([{"role":"user","content":"hi"}]);
        let chat = |extra: Value| {
            let mut body = json!({"messages":user});
            body.as_object_mut().unwrap().extend(extra.as_object().unwrap().clone());
            ("/v1/chat/completions", body)
        };
        let anthropic = |extra: Value| {
            let mut body = json!({"model":"echo","max_tokens":4,"messages":user});
            body.as_object_mut().unwrap().extend(extra.as_object().unwrap().clone());
            ("/v1/messages", body)
        };
        for ((path, body), option) in [
            (chat(json!({"frequency_penalty":0.5})), "frequency_penalty"),
            (chat(json!({"logprobs":true})), "logprobs"),
            (chat(json!({"parallel_tool_calls":false})), "parallel_tool_calls"),
            (chat(json!({"stream":true,"logit_bias":{"5":1}})), "logit_bias"),
            (("/v1/completions", json!({"prompt":"hi","suffix":"x"})), "suffix"),
            (("/v1/responses", json!({"input":"hi","top_logprobs":3})), "top_logprobs"),
            (anthropic(json!({"top_k":5})), "top_k"),
            (anthropic(json!({"stream":true,"mcp_servers":[{}]})), "mcp_servers"),
        ] {
            let reply = wire_response(path, body, Echo);
            assert!(reply.starts_with("HTTP/1.1 400") && reply.contains(option), "{reply}");
            assert!(reply.contains("invalid_request_error"), "{reply}");
        }
        for (path, body) in [
            chat(json!({"model":null,"user":"u","metadata":{"a":"b"},"store":false,"service_tier":"auto",
                "frequency_penalty":0,"logprobs":false,"top_logprobs":null,"logit_bias":{},"parallel_tool_calls":true})),
            ("/v1/completions", json!({"prompt":"hi","best_of":1,"echo":false,"suffix":null,"user":"u"})),
            anthropic(json!({"service_tier":"auto","context_management":{"edits":[]},"mcp_servers":null})),
        ] {
            let reply = wire_response(path, body, Echo);
            assert!(reply.starts_with("HTTP/1.1 200"), "{reply}");
        }
    }

    #[test]
    fn backends_without_tools_reject_them() {
        let tool = json!({"type":"function","function":{"name":"f","parameters":{"type":"object"}}});
        let user = json!([{"role":"user","content":"hi"}]);
        let ran = Arc::new(AtomicUsize::new(0));
        for (path, body, ok) in [
            ("/v1/chat/completions", json!({"messages":user,"tools":[tool]}), false),
            ("/v1/chat/completions", json!({"messages":user,"tool_choice":"required"}), false),
            ("/v1/chat/completions", json!({"messages":user,"tools":[],"tool_choice":"none"}), true),
            ("/v1/chat/completions", json!({"messages":user,"tools":null,"tool_choice":null}), true),
            ("/v1/responses", json!({"input":"hi","tools":[{"type":"function","name":"f","parameters":{"type":"object"}}]}), false),
            ("/v1/messages", json!({"model":"toolless","max_tokens":4,"messages":user,
                "tools":[{"name":"f","input_schema":{"type":"object"}}]}), false),
        ] {
            let before = ran.load(Ordering::Relaxed);
            let reply = wire_response(path, body.clone(), Toolless(ran.clone()));
            assert_eq!(reply.starts_with("HTTP/1.1 200"), ok, "{reply}");
            assert_eq!(reply.starts_with("HTTP/1.1 400") && reply.contains("does not support tools"), !ok, "{reply}");
            assert_eq!(ran.load(Ordering::Relaxed) - before, usize::from(ok), "{body}");
        }
        let reply = wire_response("/v1/chat/completions", json!({"messages":user,"tools":[tool]}), Echo);
        assert!(reply.starts_with("HTTP/1.1 200"), "{reply}");
    }

    #[test]
    fn chat_needs_a_user_or_tool_message() {
        for messages in [
            json!([{"role":"system","content":"Be brief."}]),
            json!([{"role":"assistant","content":"The planet is"}]),
        ] {
            let reply = wire_response("/v1/chat/completions", json!({"messages":messages}), Echo);
            assert!(reply.starts_with("HTTP/1.1 400") && reply.contains("no user message"), "{reply}");
        }
    }

    #[test]
    fn openai_replies_have_a_creation_time_and_streams_name_the_role_once() {
        let before = unix_seconds();
        let created = |v: &Value| {
            let created = v["created"].as_u64().expect("created");
            assert!((before..=unix_seconds()).contains(&created), "{v}");
            created
        };
        let user = json!([{"role":"user","content":"hi"}]);
        let paths = [
            ("/v1/chat/completions", json!({"messages":user})),
            ("/v1/completions", json!({"prompt":"hi"})),
        ];
        for (path, mut body) in paths {
            let reply = wire_response(path, body.clone(), Echo);
            created(&serde_json::from_str(reply.split_once("\r\n\r\n").unwrap().1).unwrap());
            body["stream"] = json!(true);
            body["stream_options"] = json!({"include_usage":true});
            let chunks = sse_chunks(&wire_response(path, body, Echo));
            assert_eq!(chunks.len(), 3);
            assert!(chunks.iter().all(|chunk| created(chunk) == created(&chunks[0])));
            if path == "/v1/chat/completions" {
                assert_eq!(chunks[0]["choices"][0]["delta"]["role"], "assistant");
                assert_eq!(chunks[1]["choices"][0]["delta"], json!({}));
            }
        }
        // A reply without any text still names it.
        struct Silent;
        impl InferenceBackend for Silent {
            fn model_id(&self) -> &str { "silent" }
            fn generate_stream(&mut self, _: &GenerateParams, _: &mut dyn FnMut(StreamEvent) -> bool) -> Result<GenerateStats, String> {
                Ok(GenerateStats::default())
            }
        }
        let chunks = sse_chunks(&wire_response("/v1/chat/completions", json!({"messages":user,"stream":true}), Silent));
        assert_eq!(chunks[0]["choices"][0]["delta"], json!({"role":"assistant"}));
    }

    #[test]
    fn early_errors_announce_that_the_connection_closes() {
        let user = json!([{"role":"user","content":"hi"}]);
        // The server keeps a connection only if it says so.
        let check = |path: &str, body: Value, slots: usize, status: &str| {
            let listener = TcpListener::bind("127.0.0.1:0").unwrap();
            let mut client = TcpStream::connect(listener.local_addr().unwrap()).unwrap();
            client.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
            let (socket, _) = listener.accept().unwrap();
            let body = body.to_string();
            write!(client, "POST {path} HTTP/1.1\r\nContent-Length: {}\r\n\r\n{body}", body.len()).unwrap();
            let (queue, _rx) = RequestQueue::new(slots);
            // Several models, so that unknown names are errors.
            handle_connection::<super::test_support::LoraFixture>(
                socket, &queue, &Arc::new(ServerMetrics::new()), &ServeConfig::default(),
                &RequestPolicy::from_backend(&super::test_support::lora().0),
            );
            let (head, reply) = super::test_support::read_one_response(&mut client);
            assert!(head.starts_with(&format!("HTTP/1.1 {status} ")), "{path} {body}: {head}");
            assert!(head.contains("Connection: close\r\n"), "{path} {body}: {head}{reply}");
            assert_eq!(client.read(&mut [0]).unwrap(), 0);
        };
        for path in ["/v1/chat/completions", "/v1/completions", "/v1/responses", "/v1/messages"] {
            check(path, json!({}), 0, "429");
            check(path, json!({}), 1, "400");
        }
        for body in [json!({"prompt":"hi","n":9}), json!({"prompt":"hi","temperature":9})] {
            check("/v1/completions", body, 1, "400");
        }
        check("/v1/chat/completions", json!({"messages":user,"model":"ghost"}), 1, "404");
        check("/v1/completions", json!({"prompt":"hi","model":"ghost"}), 1, "404");
        check("/v1/responses", json!({"input":"hi","model":"ghost"}), 1, "404");
        check("/v1/messages", json!({"model":"ghost","max_tokens":1,"messages":user}), 1, "404");
    }

    #[test]
    fn accept_errors_back_off_and_accepted_sockets_send_at_once() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let mut client = TcpStream::connect(listener.local_addr().unwrap()).unwrap();
        client.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
        let (socket, _) = listener.accept().unwrap();
        let shared = socket.try_clone().unwrap();
        client.write_all(b"GET /health HTTP/1.1\r\nConnection: close\r\n\r\n").unwrap();
        let started = Instant::now();
        let failure = || Err(std::io::Error::from_raw_os_error(24));
        serve_connections([failure(), failure(), Ok(socket)], Echo, ServeConfig::default()).unwrap();
        assert!(started.elapsed() >= 2 * ACCEPT_BACKOFF);
        assert!(shared.nodelay().unwrap());
        assert!(super::test_support::read_one_response(&mut client).0.starts_with("HTTP/1.1 200"));
    }

    #[test]
    fn strict_refusal_reminder_precedes_prompt_encoding() {
        struct CachedPrompt;
        impl InferenceBackend for CachedPrompt {
            fn strict_text_api() -> bool { true }
            fn model_id(&self) -> &str { "cached" }
            fn request_validator(&self) -> RequestValidator {
                Arc::new(|params| {
                    // The start of the prompt stays as it was, for the prefix cache.
                    assert_eq!(params.messages.len(), 7);
                    assert_eq!(params.messages[0], json!({"role":"user","content":"check"}));
                    params.prompt = params.messages[6]["content"].as_str().unwrap().into();
                    Ok(())
                })
            }
            fn generate_stream(&mut self, params: &GenerateParams, event: &mut dyn FnMut(StreamEvent) -> bool) -> Result<GenerateStats, String> {
                event(StreamEvent::Content(params.prompt.clone()));
                Ok(GenerateStats { finish_reason: "stop".into(), ..Default::default() })
            }
        }
        let mut messages = vec![json!({"role":"user","content":"check"})];
        for id in ["a", "b", "c"] {
            messages.push(json!({"role":"assistant","tool_calls":[{"id":id,"type":"function",
                "function":{"name":"read","arguments":"{}"}}]}));
            messages.push(json!({"role":"tool","tool_call_id":id,"content":"permission denied"}));
        }
        let reply = wire_response("/v1/chat/completions", json!({"messages":messages}), CachedPrompt);
        assert!(reply.contains("read tool was refused 3 times"), "{reply}");
    }

    #[test]
    fn template_kwargs_and_stop_compatibility_on_the_wire() {
        let chat = "/v1/chat/completions";
        let mut body = json!({"messages":[{"role":"user","content":"hello"}],
            "chat_template_kwargs":{"enable_thinking":false}});
        let reply = |s: String| -> String {
            assert!(s.starts_with("HTTP/1.1 200"), "{s}");
            let v: Value = serde_json::from_str(s.split_once("\r\n\r\n").unwrap().1).unwrap();
            v["choices"][0]["message"]["content"].as_str().unwrap().to_owned()
        };
        assert_eq!(reply(wire_response(chat, body.clone(), Echo)), "effort=0 stop=[] budget=32768");
        assert_eq!(reply(wire_response(chat, body.clone(), StrictEcho)), "effort=0 stop=[] budget=512");
        body["chat_template_kwargs"] = json!({"other":true});
        assert_eq!(reply(wire_response(chat, body.clone(), Echo)), "effort=0.9 stop=[] budget=32768");
        assert!(wire_response(chat, body.clone(), StrictEcho).starts_with("HTTP/1.1 400"));
        body.as_object_mut().unwrap().remove("chat_template_kwargs");
        body["stop"] = json!(["end",false,""]);
        assert_eq!(reply(wire_response(chat, body.clone(), Echo)), "effort=0.9 stop=[\"end\"] budget=32768");
        assert!(wire_response(chat, body, StrictEcho).starts_with("HTTP/1.1 400"));
        let completion = json!({"prompt":"hello","stop":["end",false]});
        let legacy = wire_response("/v1/completions", completion.clone(), Echo);
        assert!(legacy.starts_with("HTTP/1.1 200") && legacy.contains(r#"stop=[\"end\"]"#), "{legacy}");
        assert!(wire_response("/v1/completions", completion, StrictEcho).starts_with("HTTP/1.1 400"));
    }

    #[test]
    fn completion_final_events_on_the_wire() {
        let body = json!({"prompt":"hello","stream":true});
        let legacy = wire_response("/v1/completions", body.clone(), Echo);
        let strict = wire_response("/v1/completions", body, StrictEcho);
        for (sse, expected_chunks) in [(legacy, 1), (strict, 2)] {
            let mut frames: Vec<_> = sse.lines().filter_map(|s| s.strip_prefix("data: ")).collect();
            assert_eq!(frames.pop(), Some("[DONE]"));
            assert_eq!(frames.len(), expected_chunks, "{sse}");
            let first: Value = serde_json::from_str(frames[0]).unwrap();
            assert_eq!(first["choices"][0]["text"], "effort=0 stop=[] budget=512");
            if expected_chunks == 2 {
                let last: Value = serde_json::from_str(frames[1]).unwrap();
                assert_eq!(last["choices"][0]["finish_reason"], "stop");
                assert_eq!(last["usage"]["completion_tokens"], 1);
            }
        }
    }

    #[test]
    fn usage_reports_accepted_per_round_only_when_finite() {
        for (value, reported) in [(Some(2.394), true), (Some(0.0), true), (Some(f64::NAN), false), (None, false)] {
            let stats = GenerateStats {
                accept_rate_pct: Some(3.8),
                mean_k: Some(63.0),
                accepted_per_round: value,
                ..Default::default()
            };
            let mut usage = json!({});
            add_generation_metrics(&mut usage, &stats, None);
            assert_eq!(usage.get("accepted_per_round").and_then(Value::as_f64), value.filter(|_| reported));
            assert_eq!((&usage["accept_rate_pct"], &usage["mean_k"]), (&json!(3.8), &json!(63.0)));
        }
    }

    #[test]
    fn solospec_usage_and_telemetry_sum_choices_and_keep_legacy_usage_clean() {
        let solo = SoloSpecStats { proposed: 217, accepted: 55, trees: 7, sampled: false };
        let stats = GenerateStats { solospec: Some(solo), ..Default::default() };
        let mut usage = json!({});
        add_generation_metrics(&mut usage, &GenerateStats::default(), None);
        assert!(usage.get("solospec").is_none());
        add_generation_metrics(&mut usage, &stats, None);
        assert_eq!(usage["solospec"], json!(solo));
        assert!(usage.get("accept_rate_pct").is_none());
        let metrics = ServerMetrics::new();
        let request = metrics.monitor.request(2, Arc::default());
        request.activate();
        for i in [1, 0] {
            request.finish(i, &Ok(stats.clone()));
            metrics.record(&Ok(stats.clone()));
        }
        let snapshot = json!(metrics.monitor.snapshot("test"));
        assert_eq!(snapshot["recent_requests"][0]["solospec"],
            json!({"accepted":110, "proposed":434, "trees":14, "sampled":false}));
        assert!(metrics.render().contains("bare_solospec_accepted_nodes_total 110\n"));
    }

    #[test]
    fn explicit_stream_usage_on_both_openai_routes() {
        for (path, mut body) in [
            ("/v1/chat/completions", json!({"messages":[{"role":"user","content":"Hi"}],"stream":true})),
            ("/v1/completions", json!({"prompt":"Hi","stream":true})),
        ] {
            for enabled in [true, false] {
                body["stream_options"] = json!({"include_usage":enabled});
                for response in [
                    wire_response(path, body.clone(), Echo),
                    wire_response(path, body.clone(), StrictEcho),
                ] {
                    assert!(response.starts_with("HTTP/1.1 200"), "{response}");
                    let mut lines: Vec<_> = response.lines().filter_map(|s| s.strip_prefix("data: ")).collect();
                    assert_eq!(lines.pop(), Some("[DONE]"));
                    let mut chunks: Vec<Value> = lines.into_iter().map(|line| serde_json::from_str(line).unwrap()).collect();
                    if enabled {
                        let usage = chunks.pop().unwrap();
                        assert_eq!(usage["choices"], json!([]));
                        assert_eq!(usage["usage"]["completion_tokens"], 1);
                        for chunk in &chunks {
                            assert_eq!(chunk["id"], usage["id"]);
                            assert_eq!(chunk["object"], usage["object"]);
                            assert_eq!(chunk.get("usage"), Some(&Value::Null));
                        }
                    } else {
                        assert!(chunks.iter().all(|chunk| chunk.get("usage").is_none()));
                    }
                    assert_eq!(chunks.len(), 2);
                    assert_eq!(chunks.last().unwrap()["choices"][0]["finish_reason"], "stop");
                }
            }
        }
    }

    #[test]
    fn messages_json_and_sse_distinguish_matched_delimiters_from_eos() {
        struct Terminated(Option<&'static str>);
        impl InferenceBackend for Terminated {
            fn model_id(&self) -> &str { "fixture" }
            fn generate_stream(&mut self, _: &GenerateParams, _: &mut dyn FnMut(StreamEvent) -> bool) -> Result<GenerateStats, String> {
                Ok(GenerateStats {
                    finish_reason: "stop".into(),
                    stop_sequence: self.0.map(str::to_owned),
                    ..Default::default()
                })
            }
        }
        for (matched, reason) in [(Some("ars"), "stop_sequence"), (None, "end_turn")] {
            for stream in [false, true] {
                let body = json!({"model":"fixture","max_tokens":8,"stream":stream,
                    "messages":[{"role":"user","content":"planet?"}],"stop_sequences":["unused","ars"]});
                let reply = wire_response("/v1/messages", body, Terminated(matched));
                assert!(reply.starts_with("HTTP/1.1 200"), "{reply}");
                let body = reply.split_once("\r\n\r\n").unwrap().1;
                let end: Value = if stream {
                    body.lines().filter_map(|s| s.strip_prefix("data: "))
                        .map(|s| serde_json::from_str::<Value>(s).unwrap())
                        .find(|e| e["type"] == "message_delta").unwrap()["delta"].clone()
                } else {
                    serde_json::from_str(body).unwrap()
                };
                assert_eq!(end["stop_reason"], reason);
                assert_eq!(end.get("stop_sequence"), Some(&json!(matched)));
            }
        }
    }

    #[test]
    fn completion_budget_on_both_openai_routes() {
        for (path, mut body) in [
            ("/v1/chat/completions", json!({"messages":[{"role":"user","content":"Hi"}]})),
            ("/v1/completions", json!({"prompt":"Hi"})),
        ] {
            let chat = path == "/v1/chat/completions";
            body["max_completion_tokens"] = json!(1);
            assert!(wire_response(path, body.clone(), Echo).contains(if chat { "budget=1\"" } else { "budget=512\"" }));
            assert!(wire_response(path, body.clone(), StrictEcho).contains("budget=1\""));
            body["max_tokens"] = json!(1);
            assert!(wire_response(path, body.clone(), StrictEcho).contains("budget=1\""));
            body["max_tokens"] = json!(2);
            assert!(wire_response(path, body.clone(), Echo).contains(if chat { "budget=1\"" } else { "budget=2\"" }));
            assert!(wire_response(path, body.clone(), StrictEcho).starts_with("HTTP/1.1 400"));
            body.as_object_mut().unwrap().remove("max_tokens");
            for bad in [json!(-1), json!(0), json!(1.5), json!("1"), Value::Null] {
                body["max_completion_tokens"] = bad;
                let response = wire_response(path, body.clone(), Echo);
                if chat && !body["max_completion_tokens"].is_null() {
                    assert!(response.starts_with("HTTP/1.1 400"));
                } else {
                    assert!(response.contains(if chat { "budget=32768\"" } else { "budget=512\"" }));
                }
                assert!(wire_response(path, body.clone(), StrictEcho).starts_with("HTTP/1.1 400"));
            }
            body.as_object_mut().unwrap().remove("max_completion_tokens");
            body["max_tokens"] = json!(0);
            assert!(wire_response(path, body.clone(), Echo).starts_with("HTTP/1.1 400"));
            assert!(wire_response(path, body.clone(), StrictEcho).starts_with("HTTP/1.1 400"));
            body["max_tokens"] = Value::Null;
            assert!(wire_response(path, body.clone(), Echo).contains(if chat { "budget=32768\"" } else { "budget=512\"" }));
            assert!(wire_response(path, body.clone(), StrictEcho).starts_with("HTTP/1.1 400"));
        }
    }

    #[test]
    fn redacted_assistant_blocks_on_both_messages_routes() {
        let body = json!({"model":"echo","max_tokens":2,"messages":[
            {"role":"user","content":"hello"}, {"role":"assistant","content":[
            {"type":"text","text":"visible"},{"type":"redacted_thinking","data":"opaque"}]}]});
        let legacy = anthropic::parse(body.to_string().as_bytes(), false, false).unwrap();
        assert_eq!(legacy.params.messages[1], json!({"role":"assistant","content":[{"type":"text","text":"visible"}]}));
        for path in ["/v1/messages", "/v1/messages/count_tokens"] {
            assert!(wire_response(path, body.clone(), Echo).starts_with("HTTP/1.1 200"));
            let error = wire_response(path, body.clone(), StrictEcho);
            assert!(error.starts_with("HTTP/1.1 400") && error.contains("redacted_thinking"), "{error}");
        }
    }

    #[test]
    fn structured_completion_in_sse_and_non_streaming_envelopes() {
        let sse = fixture_http_response(chat_body(json!({"type":"json_object"}), true), false);
        assert!(
            sse.starts_with("HTTP/1.1 200 OK") && sse.contains("Content-Type: text/event-stream")
        );
        let mut collected = String::new();
        let mut saw_reasoning = false;
        let mut saw_finish = false;
        for line in sse.lines().filter_map(|line| line.strip_prefix("data: ")) {
            if line == "[DONE]" {
                break;
            }
            let chunk: Value = serde_json::from_str(line).unwrap();
            let choice = &chunk["choices"][0];
            if let Some(delta) = choice["delta"]["content"].as_str() {
                collected.push_str(delta);
            }
            saw_reasoning |= choice["delta"]["reasoning_content"] == "private calculation";
            saw_finish |= choice["finish_reason"] == "stop" && chunk["usage"]["total_tokens"] == 13
                && chunk["usage"]["prompt_tokens_details"]["cached_tokens"] == 5;
        }
        assert!(saw_reasoning && saw_finish && sse.ends_with("data: [DONE]\n\n"));
        assert_eq!(
            serde_json::from_str::<Value>(&collected).unwrap(),
            json!({"ok":true})
        );

        let full = fixture_http_response(chat_body(json!({"type":"json_object"}), false), false);
        let full: Value = serde_json::from_str(full.split_once("\r\n\r\n").unwrap().1).unwrap();
        assert_eq!(full["choices"][0]["message"]["content"], "{\"ok\":true}");
        assert_eq!(
            full["choices"][0]["message"]["reasoning_content"],
            "private calculation"
        );
        assert_eq!(full["choices"][0]["finish_reason"], "stop");
        assert_eq!(full["usage"]["prompt_tokens_details"]["cached_tokens"], 5);

        let error = fixture_http_response(chat_body(json!({"type":"json_object"}), true), true);
        assert!(error.contains("grammar exhausted") && error.ends_with("data: [DONE]\n\n"));
        assert!(!error.contains("\"finish_reason\":\"stop\""));
    }

    /// Mimics Qwen4: counts precede the text they decode to; `</think>` is the
    /// last counted token and yields no text of its own.
    enum ReasoningFixture {
        /// `effort != "off"`: the prompt prefilled `<think>\n`.
        Prefilled,
        /// `effort == "off"`: an exact counter that saw no thinking.
        NoThinking,
        /// A backend that cannot attribute tokens to reasoning.
        Unknown,
    }

    impl InferenceBackend for ReasoningFixture {
        fn model_id(&self) -> &str {
            "fixture"
        }

        fn generate_stream(
            &mut self,
            _params: &GenerateParams,
            on_event: &mut dyn FnMut(StreamEvent) -> bool,
        ) -> Result<GenerateStats, String> {
            let reasoning_tokens = match self {
                Self::Prefilled => {
                    on_event(StreamEvent::ReasoningTokens(1));
                    on_event(StreamEvent::Reasoning("let".into()));
                    on_event(StreamEvent::ReasoningTokens(2));
                    on_event(StreamEvent::Reasoning(" me think".into()));
                    on_event(StreamEvent::ReasoningTokens(3));
                    Some(3)
                }
                Self::NoThinking => Some(0),
                Self::Unknown => {
                    on_event(StreamEvent::Reasoning("hmm".into()));
                    None
                }
            };
            on_event(StreamEvent::Content("Hi".into()));
            on_event(StreamEvent::Content(".".into()));
            Ok(GenerateStats {
                prompt_tokens: 7,
                completion_tokens: reasoning_tokens.unwrap_or(1) + 3,
                finish_reason: "stop".into(),
                decode_tok_s: Some(61.5),
                reasoning_tokens,
                ..Default::default()
            })
        }
    }

    fn reasoning_http_response(backend: ReasoningFixture, stream: bool) -> String {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let mut client = TcpStream::connect(listener.local_addr().unwrap()).unwrap();
        client
            .set_read_timeout(Some(std::time::Duration::from_secs(5)))
            .unwrap();
        let (socket, _) = listener.accept().unwrap();
        let body = json!({"messages":[{"role":"user","content":"hi"}],"stream":stream}).to_string();
        write!(client, "POST /v1/chat/completions HTTP/1.1\r\nConnection: close\r\nContent-Length: {}\r\n\r\n{body}", body.len()).unwrap();
        serve_connections([Ok(socket)], backend, ServeConfig::default()).unwrap();
        let mut response = String::new();
        client.read_to_string(&mut response).unwrap();
        response
    }

    fn sse_chunks(response: &str) -> Vec<Value> {
        response
            .lines()
            .filter_map(|line| line.strip_prefix("data: "))
            .take_while(|line| *line != "[DONE]")
            .map(|line| serde_json::from_str(line).unwrap())
            .collect()
    }

    #[test]
    fn reasoning_tokens_stream_live_on_deltas_and_in_final_usage() {
        let chunks = sse_chunks(&reasoning_http_response(ReasoningFixture::Prefilled, true));
        let deltas: Vec<&Value> = chunks.iter().map(|c| &c["choices"][0]["delta"]).collect();
        // Standard fields are untouched; the running count rides alongside them.
        assert_eq!(deltas[0], &json!({"role":"assistant","reasoning_content":"let","reasoning_tokens":1}));
        assert_eq!(deltas[1], &json!({"reasoning_content":" me think","reasoning_tokens":2}));
        // The closing tag's count arrives with the first content, before usage.
        assert_eq!(deltas[2], &json!({"content":"Hi","reasoning_tokens":3}));
        assert_eq!(deltas[3], &json!({"content":"."}));
        let usage = &chunks.last().unwrap()["usage"];
        assert_eq!(usage["completion_tokens_details"], json!({"reasoning_tokens":3}));
        assert_eq!(usage["completion_tokens"], 6);
        assert_eq!(usage["decode_tok_s"], 61.5);

        let full = reasoning_http_response(ReasoningFixture::Prefilled, false);
        let full: Value = serde_json::from_str(full.split_once("\r\n\r\n").unwrap().1).unwrap();
        assert_eq!(full["usage"]["completion_tokens_details"]["reasoning_tokens"], 3);
        assert_eq!(full["choices"][0]["message"]["reasoning_content"], "let me think");
    }

    #[test]
    fn reasoning_tokens_zero_without_thinking_and_absent_when_unknown() {
        let chunks = sse_chunks(&reasoning_http_response(ReasoningFixture::NoThinking, true));
        assert!(chunks.iter().all(|c| c["choices"][0]["delta"].get("reasoning_tokens").is_none()));
        assert_eq!(
            chunks.last().unwrap()["usage"]["completion_tokens_details"]["reasoning_tokens"],
            0
        );
        let full = reasoning_http_response(ReasoningFixture::NoThinking, false);
        let full: Value = serde_json::from_str(full.split_once("\r\n\r\n").unwrap().1).unwrap();
        assert_eq!(full["usage"]["completion_tokens_details"]["reasoning_tokens"], 0);

        for stream in [true, false] {
            let response = reasoning_http_response(ReasoningFixture::Unknown, stream);
            assert!(!response.contains("reasoning_tokens"), "{response}");
            assert!(response.contains("hmm"));
        }
    }

    pub(crate) fn parse_raw(raw: &[u8], max_body: usize) -> Result<(RequestHead, Vec<u8>), HttpError> {
        let mut reader = std::io::Cursor::new(raw);
        let head = read_request_head(&mut reader)?;
        let body = if head.chunked {
            read_chunked_body(&mut reader, max_body, |_, _| {})?
        } else {
            read_request_body(&mut reader, head.content_len, max_body)?
        };
        Ok((head, body))
    }

    pub(crate) fn status_of(raw: &[u8], max_body: usize) -> &'static str {
        match parse_raw(raw, max_body) {
            Ok(_) => "ok",
            Err(e) => e.status,
        }
    }

    #[test]
    fn oversized_content_length_is_rejected_before_allocation() {
        // usize::MAX would abort the test process if it were ever allocated.
        let raw = format!("POST /v1/chat/completions HTTP/1.1\r\nContent-Length: {}\r\n\r\n", usize::MAX);
        let err = parse_raw(raw.as_bytes(), DEFAULT_MAX_BODY_BYTES).err().unwrap();
        assert_eq!(err.status, "413 Payload Too Large");
        assert_eq!(status_of(b"POST / HTTP/1.1\r\nContent-Length: 1025\r\n\r\n", 1024), "413 Payload Too Large");
        let (head, body) = parse_raw(b"POST /v1/x?q=1 HTTP/1.1\r\nContent-Length: 4\r\n\r\nbody", 4).ok().unwrap();
        assert_eq!((head.method.as_str(), head.path.as_str(), body.as_slice()), ("POST", "/v1/x", &b"body"[..]));
    }

    #[test]
    fn oversized_or_unterminated_headers_are_rejected() {
        let long_line = vec![b'G'; MAX_REQUEST_LINE_BYTES + 100];
        assert_eq!(status_of(&long_line, 1024), "400 Bad Request");
        assert_eq!(status_of(b"GET /health HTTP/1.1", 1024), "400 Bad Request");
        assert_eq!(status_of(b"", 1024), "400 Bad Request");

        let mut huge_header = b"GET /health HTTP/1.1\r\nX-Big: ".to_vec();
        huge_header.extend(std::iter::repeat_n(b'a', MAX_HEADER_BYTES + 10));
        assert_eq!(status_of(&huge_header, 1024), HEADERS_TOO_LARGE);

        let mut many = String::from("GET /health HTTP/1.1\r\n");
        for i in 0..=MAX_HEADER_COUNT {
            many.push_str(&format!("X-H{i}: v\r\n"));
        }
        many.push_str("\r\n");
        assert_eq!(status_of(many.as_bytes(), 1024), HEADERS_TOO_LARGE);

        assert_eq!(status_of(b"GET /health HTTP/1.1\r\nX-Unfinished: 1", 1024), "400 Bad Request");
        assert_eq!(
            status_of(b"POST / HTTP/1.1\r\nTransfer-Encoding: gzip\r\n\r\n", 1024),
            "501 Not Implemented"
        );
        assert_eq!(
            status_of(b"POST / HTTP/1.1\r\nContent-Length: 2\r\nContent-Length: 3\r\n\r\nabc", 1024),
            "400 Bad Request"
        );
        assert_eq!(status_of(b"POST / HTTP/1.1\r\nContent-Length: 2\r\nContent-Length: 2\r\n\r\nab", 1024), "ok");
        for bad in ["-1", "1e3", "", "12 3", "+5"] {
            let raw = format!("POST / HTTP/1.1\r\nContent-Length: {bad}\r\n\r\n");
            assert_eq!(status_of(raw.as_bytes(), 1024), "400 Bad Request", "{bad:?}");
        }
        assert_eq!(status_of(b"GET / HTTP/1.1\r\nno-colon-here\r\n\r\n", 1024), "400 Bad Request");
    }

    #[test]
    fn constant_time_authorization() {
        assert!(constant_time_eq(b"secret", b"secret"));
        assert!(constant_time_eq(b"", b""));
        assert!(!constant_time_eq(b"secret", b"secreT"));
        assert!(!constant_time_eq(b"secret", b"secret2"));
        assert!(!constant_time_eq(b"", b"secret"));

        let auth = |pairs: &[(&str, &str)], key: Option<&str>| {
            let hdrs: HashMap<String, String> =
                pairs.iter().map(|(k, v)| (k.to_string(), v.to_string())).collect();
            is_authorized(&hdrs, key)
        };
        assert!(auth(&[], None));
        assert!(auth(&[("authorization", "Bearer anything")], None));
        assert!(!auth(&[], Some("secret")));
        assert!(auth(&[("authorization", "Bearer secret")], Some("secret")));
        assert!(auth(&[("authorization", "bearer secret")], Some("secret")));
        assert!(auth(&[("x-api-key", "secret")], Some("secret")));
        assert!(!auth(&[("x-api-key", "secre")], Some("secret")));
        assert!(!auth(&[("x-api-key", "secret-longer")], Some("secret")));
        assert!(!auth(&[("authorization", "Basic secret")], Some("secret")));
        assert!(!auth(&[("authorization", "secret")], Some("secret")));
        assert!(!auth(&[("authorization", "Bearer ")], Some("secret")));
        assert!(!auth(&[("x-api-key", "")], Some("secret")));
        assert!(auth(&[("x-api-key", "wrong"), ("authorization", "Bearer secret")], Some("secret")));
    }

    #[test]
    fn loopback_detection_and_network_warning() {
        for host in ["127.0.0.1", "::1", "[::1]", "localhost", "LOCALHOST", "127.0.0.2"] {
            assert!(is_loopback_host(host), "{host}");
        }
        for host in ["0.0.0.0", "::", "192.168.1.10", "example.com"] {
            assert!(!is_loopback_host(host), "{host}");
        }
        assert_eq!(bind_address("::1", 8080), "[::1]:8080");
        assert_eq!(bind_address("127.0.0.1", 8080), "127.0.0.1:8080");
        let open = ServeConfig::default();
        let warning = network_auth_warning("0.0.0.0", 8080, &open).unwrap();
        assert!(warning.starts_with("WARNING: bare serve is listening on 0.0.0.0:8080 without --api-key or BARE_API_KEY"));
        assert!(network_auth_warning("127.0.0.1", 8080, &open).is_none());
        let keyed = ServeConfig { api_key: Some("k".into()), ..Default::default() };
        assert!(network_auth_warning("0.0.0.0", 8080, &keyed).is_none());
        assert!(validate_cors_origin("*").is_ok());
        assert!(validate_cors_origin("http://localhost:3000").is_ok());
        assert!(validate_cors_origin("http://a\r\nX-Injected: 1").is_err());
        assert!(validate_cors_origin("").is_err());
    }

    /// Echo backend whose first `panics` generations panic.
    pub(crate) struct PanicFixture {
        pub(crate) panics: usize,
    }

    impl InferenceBackend for PanicFixture {
        fn model_id(&self) -> &str {
            "panic-fixture"
        }

        fn generate_stream(
            &mut self,
            _params: &GenerateParams,
            on_event: &mut dyn FnMut(StreamEvent) -> bool,
        ) -> Result<GenerateStats, String> {
            if self.panics > 0 {
                self.panics -= 1;
                panic!("fixture backend panic");
            }
            on_event(StreamEvent::Content("pong".into()));
            Ok(GenerateStats { prompt_tokens: 1, completion_tokens: 1, finish_reason: "stop".into(), ..Default::default() })
        }
    }

    /// Adds `Connection: close` to a raw request so helpers can read the response
    /// to EOF (the production default for HTTP/1.1 is a persistent connection).
    fn close_request(request: &str) -> String {
        request.replacen("\r\n\r\n", "\r\nConnection: close\r\n\r\n", 1)
    }

    /// Serves `requests` sequentially on one server and returns each raw response.
    fn serve_raw(config: ServeConfig, backend: PanicFixture, requests: &[String]) -> Vec<String> {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let n = requests.len();
        let server = std::thread::spawn(move || {
            serve_connections(listener.incoming().take(n), backend, config).unwrap();
        });
        let responses = requests
            .iter()
            .map(|request| {
                let request = close_request(request);
                let mut client = TcpStream::connect(addr).unwrap();
                client.set_read_timeout(Some(std::time::Duration::from_secs(10))).unwrap();
                client.write_all(request.as_bytes()).unwrap();
                let mut response = String::new();
                client.read_to_string(&mut response).unwrap();
                response
            })
            .collect();
        server.join().unwrap();
        responses
    }

    fn get(path: &str, extra: &str) -> String {
        format!("GET {path} HTTP/1.1\r\nHost: localhost\r\n{extra}\r\n")
    }

    fn chat_request() -> String {
        let body = json!({"messages":[{"role":"user","content":"ping"}]}).to_string();
        format!("POST /v1/chat/completions HTTP/1.1\r\nContent-Length: {}\r\n\r\n{body}", body.len())
    }

    #[test]
    fn qwen4_protocol_openai_and_anthropic_conflicts_are_http_400() {
        let mut requests = Vec::new();
        for (path, mut body) in [
            ("/v1/chat/completions", json!({"enable_thinking":false,"reasoning_effort":"high"})),
            ("/v1/chat/completions", json!({"enable_thinking":false,"reasoning_effort":"low"})),
            ("/v1/chat/completions", json!({"enable_thinking":false,"reasoning_effort":"xhigh"})),
            ("/v1/chat/completions", json!({"enable_thinking":true,"reasoning_effort":"none"})),
            ("/v1/chat/completions", json!({"chat_template_kwargs":{"enable_thinking":true},"reasoning_effort":"off"})),
            ("/v1/chat/completions", json!({"chat_template_kwargs":{"enable_thinking":false},"reasoning_effort":0.1})),
            ("/v1/chat/completions", json!({"enable_thinking":true,"chat_template_kwargs":{"enable_thinking":false}})),
            ("/v1/chat/completions", json!({"reasoning_effort":0.990000001})),
            ("/v1/messages", json!({"thinking":{"type":"disabled"},"reasoning_effort":"high"})),
            ("/v1/messages", json!({"thinking":{"type":"enabled","budget_tokens":1024},"reasoning_effort":"off"})),
            ("/v1/messages", json!({"thinking":{"type":"adaptive"},"chat_template_kwargs":{"enable_thinking":false}})),
        ] {
            body["messages"] = json!([{"role":"user","content":"test"}]);
            body["model"] = json!("fixture");
            body["max_tokens"] = json!(32);
            let body = body.to_string();
            requests.push(format!("POST {path} HTTP/1.1\r\nContent-Length: {}\r\n\r\n{body}", body.len()));
        }
        for response in serve_raw(ServeConfig::default(), PanicFixture { panics: 0 }, &requests) {
            assert!(response.starts_with("HTTP/1.1 400 Bad Request"), "{response}");
            let (_, body) = response.split_once("\r\n\r\n").unwrap();
            let error: Value = serde_json::from_str(body).unwrap();
            assert_eq!(error["error"]["type"], "invalid_request_error");
        }
    }

    #[test]
    fn openai_requests_with_empty_messages_or_bad_sampling_are_http_400() {
        let user = json!([{"role":"user","content":"hi"}]);
        let cases = [
            ("/v1/chat/completions", json!({"messages":[]}), "messages must be a nonempty array"),
            ("/v1/chat/completions", json!({"messages":[{"role":"wizard","content":"hi"}]}), "messages[0].role must be"),
            ("/v1/chat/completions", json!({"messages":[{"role":"user"}]}), "messages[0].content is required for user messages"),
            ("/v1/chat/completions", json!({"messages":[{"role":"user","content":"a"},{"role":"tool","content":null}]}), "messages[1].content is required for tool messages"),
            ("/v1/chat/completions", json!({"messages":user,"temperature":-1}), "temperature must be between 0 and 2"),
            ("/v1/chat/completions", json!({"messages":user,"temperature":2.5}), "temperature must be between 0 and 2"),
            ("/v1/chat/completions", json!({"messages":user,"top_p":1.5}), "top_p must be between 0 and 1"),
            ("/v1/completions", json!({"prompt":"hi","temperature":3}), "temperature must be between 0 and 2"),
            ("/v1/completions", json!({"prompt":"hi","top_p":-0.1}), "top_p must be between 0 and 1"),
            ("/v1/chat/completions", json!({"messages":user,"presence_penalty":2.5}), "presence_penalty must be between -2 and 2"),
            ("/v1/chat/completions", json!({"messages":user,"presence_penalty":-2.01}), "presence_penalty must be between -2 and 2"),
            ("/v1/chat/completions", json!({"messages":user,"repetition_penalty":0}), "repetition_penalty must be greater than 0 and at most 4"),
            ("/v1/chat/completions", json!({"messages":user,"repetition_penalty":4.5}), "repetition_penalty must be greater than 0 and at most 4"),
            ("/v1/chat/completions", json!({"messages":user,"top_k":-2}), "top_k must be a non-negative integer or -1"),
            ("/v1/completions", json!({"prompt":"hi","presence_penalty":3}), "presence_penalty must be between -2 and 2"),
            ("/v1/completions", json!({"prompt":"hi","repetition_penalty":-1}), "repetition_penalty must be greater than 0 and at most 4"),
            ("/v1/completions", json!({"prompt":"hi","top_k":-5}), "top_k must be a non-negative integer or -1"),
        ];
        let requests: Vec<String> = cases
            .iter()
            .map(|(path, body, _)| {
                let body = body.to_string();
                format!("POST {path} HTTP/1.1\r\nContent-Length: {}\r\n\r\n{body}", body.len())
            })
            .collect();
        let responses = serve_raw(ServeConfig::default(), PanicFixture { panics: 0 }, &requests);
        for ((_, _, expected), response) in cases.iter().zip(responses) {
            assert!(response.starts_with("HTTP/1.1 400 Bad Request"), "{response}");
            assert!(response.contains(expected), "expected {expected:?} in {response}");
        }
    }

    #[test]
    fn openai_accepts_assistant_tool_call_turns_and_edge_sampling_values() {
        let messages = json!([
            {"role":"developer","content":"Be brief."},
            {"role":"user","content":[{"type":"text","text":"hi"}]},
            {"role":"assistant","content":null,"tool_calls":[{"id":"c","type":"function","function":{"name":"f","arguments":"{}"}}]},
            {"role":"tool","tool_call_id":"c","content":"ok"}
        ]);
        for extra in [json!({}), json!({"temperature":0,"top_p":0}), json!({"temperature":2,"top_p":1})] {
            let mut body = json!({"messages":messages});
            body.as_object_mut().unwrap().extend(extra.as_object().unwrap().clone());
            assert!(parse_chat_request::<PanicFixture>(body.to_string().as_bytes()).is_ok(), "{body}");
        }
    }

    #[test]
    fn openai_penalties_and_top_k_parse_with_defaults() {
        let user = json!([{"role":"user","content":"hi"}]);
        let (params, _) =
            parse_chat_request::<PanicFixture>(json!({"messages":user}).to_string().as_bytes()).unwrap();
        assert_eq!((params.top_k, params.presence_penalty, params.repetition_penalty), (0, 0.0, 1.0));
        assert!(params.unsupported_options.is_empty());
        let body = json!({"messages":user,"top_k":40,"presence_penalty":-2,"repetition_penalty":4});
        let (params, _) = parse_chat_request::<PanicFixture>(body.to_string().as_bytes()).unwrap();
        assert_eq!((params.top_k, params.presence_penalty, params.repetition_penalty), (40, -2.0, 4.0));
        assert!(params.unsupported_options.is_empty(), "{:?}", params.unsupported_options);
        let body = json!({"messages":user,"top_k":-1,"repetition_penalty":1e-3});
        let (params, _) = parse_chat_request::<PanicFixture>(body.to_string().as_bytes()).unwrap();
        assert_eq!((params.top_k, params.repetition_penalty), (0, 1e-3));
        assert_eq!(validate_penalties(None, None, None), Ok(None));
        assert!(validate_penalties(None, Some(f32::NAN), None).is_err());
        assert!(validate_penalties(None, None, Some(f32::INFINITY)).is_err());
        let (parsed, _, _) =
            parse_completion_request(json!({"prompt":"hi","top_k":7,"presence_penalty":0.5,"repetition_penalty":1.2}).to_string().as_bytes(), &SamplingDefaults::default()).unwrap();
        assert_eq!((parsed.top_k, parsed.presence_penalty, parsed.repetition_penalty), (Some(7), Some(0.5), Some(1.2)));
        let defaults = GenerateParams::default();
        assert_eq!((defaults.top_k, defaults.presence_penalty, defaults.repetition_penalty), (0, 0.0, 1.0));
    }

    #[test]
    fn qwen4_protocol_effort_history_and_stop_helpers() {
        let mut body = json!({
            "messages":[
                {"role":"user","content":"first"},
                {"role":"assistant","content":"reply","reasoning":"prior"},
                {"role":"user","content":"next"},
                {"role":"assistant","content":"reply","reasoning_content":"current"},
                {"role":"tool","content":"result"}
            ]
        });
        for (request, legacy, mapped) in [
            (Value::Null, 0.9, "high"),
            (json!("off"), 0.0, "off"),
            (json!("none"), 0.0, "off"),
            (json!("minimal"), 0.1, "low"),
            (json!("low"), 0.2, "low"),
            (json!("medium"), 0.7, "high"),
            (json!("high"), 0.9, "high"),
            (json!("xhigh"), 0.99, "xhigh"),
            (json!("max"), 0.99, "xhigh"),
            (json!(0.55), 0.55, "high"),
        ] {
            body["reasoning_effort"] = request;
            let (params, _) = parse_chat_request::<StructuredFixture>(body.to_string().as_bytes()).unwrap();
            assert_eq!(params.reasoning_effort, legacy);
            assert_eq!(params.qwen4_reasoning_effort(), mapped);
            assert_eq!(params.messages[1]["reasoning"], "prior");
        }
        body["reasoning_effort"] = Value::Null;
        body["chat_template_kwargs"] = json!({"enable_thinking":false,"preserve_thinking":false});
        let (params, _) = parse_chat_request::<StructuredFixture>(body.to_string().as_bytes()).unwrap();
        assert_eq!(params.qwen4_reasoning_effort(), "off");
        assert!(params.messages[1].get("reasoning").is_none());
        assert_eq!(params.messages[3]["reasoning_content"], "current");

        let mut body = json!({"model":"fixture","max_tokens":32,"messages":[{"role":"user","content":"test"}]});
        for (thinking, legacy, mapped) in [
            (Value::Null, 0.0, "off"),
            (json!({"type":"disabled"}), 0.0, "off"),
            (json!({"type":"adaptive"}), 0.5, "high"),
            (json!({"type":"enabled","budget_tokens":2048}), 0.2, "low"),
            (json!({"type":"enabled","budget_tokens":2049}), 0.5, "high"),
            (json!({"type":"enabled","budget_tokens":8192}), 0.5, "high"),
            (json!({"type":"enabled","budget_tokens":8193}), 0.8, "xhigh"),
        ] {
            body["thinking"] = thinking;
            let params = anthropic::parse(body.to_string().as_bytes(), false, false).unwrap().params;
            assert_eq!(params.reasoning_effort, legacy);
            assert_eq!(params.qwen4_reasoning_effort(), mapped);
        }
        assert_eq!(merge_stop_token_ids(&QWEN4_EOS_TOKEN_IDS, &[99, 248044, 99]), [248046, 248044, 99]);
        assert_eq!(merge_stop_token_ids(&[7], &[]), [7]);
    }

    #[test]
    fn metrics_requires_auth_only_when_a_key_is_set() {
        let keyed = ServeConfig { api_key: Some("secret".into()), ..Default::default() };
        let r = serve_raw(
            keyed,
            PanicFixture { panics: 0 },
            &[
                get("/metrics", ""),
                get("/metrics", "x-api-key: wrong\r\n"),
                get("/metrics", "Authorization: Bearer secret\r\n"),
                get("/health", ""),
            ],
        );
        assert!(r[0].starts_with("HTTP/1.1 401 Unauthorized"), "{}", r[0]);
        assert!(r[1].starts_with("HTTP/1.1 401 Unauthorized"), "{}", r[1]);
        assert!(r[2].starts_with("HTTP/1.1 200 OK"), "{}", r[2]);
        assert!(r[3].starts_with("HTTP/1.1 200 OK") && r[3].contains(r#"{"status":"ok"}"#), "{}", r[3]);

        let r = serve_raw(ServeConfig::default(), PanicFixture { panics: 0 }, &[get("/metrics", ""), get("/health", "")]);
        assert!(r[0].starts_with("HTTP/1.1 200 OK"), "{}", r[0]);
        assert!(r[1].starts_with("HTTP/1.1 200 OK"), "{}", r[1]);
    }

    #[test]
    fn telemetry_requires_auth_and_records_one_stats_only_row_per_request() {
        let (ready, live) = mpsc::channel();
        let response = serve_raw(
            ServeConfig { api_key: Some("secret".into()), on_listening: Some(ready), ..Default::default() },
            PanicFixture { panics: 0 },
            &[
                get("/telemetry/v1", ""),
                get("/telemetry/v1", "x-api-key: wrong\r\n"),
                get("/telemetry/v1", "Authorization: Bearer secret\r\n"),
                {
                    let body = r#"{"prompt":"private prompt","n":2,"temperature":0.7}"#;
                    format!(
                        "POST /v1/completions HTTP/1.1\r\nAuthorization: Bearer secret\r\nContent-Length: {}\r\n\r\n{body}",
                        body.len()
                    )
                },
                get("/telemetry/v1", "x-api-key: secret\r\n"),
            ],
        );
        assert!(response[0].starts_with("HTTP/1.1 401"), "{}", response[0]);
        assert!(response[1].starts_with("HTTP/1.1 401"), "{}", response[1]);
        assert!(response[2].starts_with("HTTP/1.1 200"), "{}", response[2]);
        assert!(response[3].starts_with("HTTP/1.1 200"), "{}", response[3]);
        assert!(response[4].starts_with("HTTP/1.1 200"), "{}", response[4]);
        let snapshot = |response: &str| {
            serde_json::from_str::<Value>(response.split_once("\r\n\r\n").unwrap().1).unwrap()
        };
        let before = snapshot(&response[2]);
        let after = snapshot(&response[4]);
        let (local, served) = live.try_recv().unwrap().sample("panic-fixture");
        assert_eq!(served, 1, "two choices still count as one request");
        assert_eq!(local.instance_id, after["instance_id"]);
        assert_eq!((local.active_requests, local.queued_requests), (0, 0));
        assert_eq!(before["recent_requests"], json!([]));
        let power = before.get("gpu_power_mw").expect("power is part of the telemetry schema");
        assert!(power.is_null() || power.is_u64());
        assert_eq!(after["model"], "panic-fixture");
        assert_eq!(before["instance_id"], after["instance_id"]);
        assert_eq!(after["queued_requests"], 0);
        assert_eq!(after["active_requests"], 0);
        assert_eq!(after["output_tokens_total"], 2);
        let rows = after["recent_requests"].as_array().unwrap();
        assert_eq!(rows.len(), 1);
        assert_eq!(rows[0]["status"], "done");
        assert_eq!(rows[0]["prompt_tokens"], 1);
        assert_eq!(rows[0]["output_tokens"], 2);
        assert_eq!(rows[0]["decode_tok_s"], Value::Null);
        assert!(!response[4].contains("private prompt") && !response[4].contains("pong"));
    }

    #[test]
    fn telemetry_bounds_history_and_records_a_failed_worker() {
        let mut requests = vec![chat_request(); 34];
        requests.push(get("/telemetry/v1", ""));
        let responses = serve_raw(ServeConfig::default(), PanicFixture { panics: 1 }, &requests);
        assert!(responses[0].starts_with("HTTP/1.1 500"), "{}", responses[0]);
        let response = responses.last().unwrap();
        assert!(response.starts_with("HTTP/1.1 200"), "{response}");
        let snapshot: Value =
            serde_json::from_str(response.split_once("\r\n\r\n").unwrap().1).unwrap();
        let recent = snapshot["recent_requests"].as_array().unwrap();
        assert_eq!(recent.len(), 32);
        assert!(recent.iter().all(|row| row["status"] == "done"));

        let responses = serve_raw(
            ServeConfig::default(),
            PanicFixture { panics: 1 },
            &[chat_request(), get("/telemetry/v1", "")],
        );
        let snapshot: Value =
            serde_json::from_str(responses[1].split_once("\r\n\r\n").unwrap().1).unwrap();
        assert_eq!(snapshot["active_requests"], 0);
        assert_eq!(snapshot["recent_requests"][0]["status"], "error");
    }

    #[test]
    fn oversized_authorized_body_gets_413_over_http() {
        let keyed = ServeConfig { api_key: Some("secret".into()), max_body_bytes: 1024, ..Default::default() };
        let r = serve_raw(
            keyed,
            PanicFixture { panics: 0 },
            &[
                format!("POST /v1/chat/completions HTTP/1.1\r\nAuthorization: Bearer secret\r\nContent-Length: {}\r\n\r\n", 1u64 << 40),
                format!("GET /health HTTP/1.1\r\nX-Big: {}\r\n\r\n", "a".repeat(MAX_HEADER_BYTES)),
                String::from("POST /v1/chat/completions HTTP/1.1\r\nTransfer-Encoding: gzip\r\n\r\n"),
            ],
        );
        assert!(r[0].starts_with("HTTP/1.1 413 Payload Too Large"), "{}", r[0]);
        assert!(r[1].starts_with("HTTP/1.1 431 Request Header Fields Too Large"), "{}", r[1]);
        assert!(r[2].starts_with("HTTP/1.1 501 Not Implemented"), "{}", r[2]);
    }

    #[test]
    fn connection_cap_delivers_503_to_late_request() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let held = TcpStream::connect(addr).unwrap();
        let mut rejected = TcpStream::connect(addr).unwrap();
        rejected.set_read_timeout(Some(Duration::from_secs(2))).unwrap();
        let config = ServeConfig { max_connections: 1, ..Default::default() };
        serve_connections(listener.incoming().take(2), PanicFixture { panics: 0 }, config).unwrap();

        // Both sockets were accepted before any of the second request was sent.
        rejected.write_all(b"GET /health HTTP/1.1\r\n").unwrap();
        std::thread::sleep(Duration::from_millis(25));
        rejected.write_all(b"Host: localhost\r\n\r\n").unwrap();
        let mut response = String::new();
        rejected.read_to_string(&mut response).unwrap();
        let (head, body) = response.split_once("\r\n\r\n").unwrap();
        assert!(head.starts_with("HTTP/1.1 503 Service Unavailable"), "{head}");
        let body: Value = serde_json::from_str(body).unwrap();
        assert_eq!(body["error"]["type"], "server_error");
        assert_eq!(body["error"]["message"], "connection limit reached");
        drop(held);
    }

    #[test]
    fn trickled_headers_exceed_the_total_deadline() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let mut client = TcpStream::connect(addr).unwrap();
        client.set_read_timeout(Some(Duration::from_secs(2))).unwrap();
        let config = ServeConfig { header_timeout: Duration::from_millis(200), ..Default::default() };
        serve_connections(listener.incoming().take(1), PanicFixture { panics: 0 }, config).unwrap();

        client.write_all(b"GET /health HTTP/1.1\r\nX-Slow: ").unwrap();
        let start = Instant::now();
        let mut writer = client.try_clone().unwrap();
        let trickle = std::thread::spawn(move || {
            for _ in 0..40 {
                std::thread::sleep(Duration::from_millis(25));
                if writer.write_all(b"x").is_err() {
                    break;
                }
            }
        });
        let mut response = String::new();
        client.read_to_string(&mut response).unwrap();
        assert!(response.starts_with("HTTP/1.1 408 Request Timeout"), "{response}");
        assert!(start.elapsed() < Duration::from_millis(800));
        trickle.join().unwrap();
    }

    #[test]
    fn routes_without_a_body_respond_without_waiting_for_one() {
        let config = ServeConfig {
            api_key: Some("secret".into()),
            cors_origin: Some("*".into()),
            ..Default::default()
        };
        let cases = [
            ("OPTIONS /v1/chat/completions", "", "204 No Content"),
            ("GET /health", "", "200 OK"),
            ("GET /metrics", "Authorization: Bearer secret\r\n", "200 OK"),
            ("GET /v1/models", "Authorization: Bearer secret\r\n", "200 OK"),
            ("POST /health", "", "404 Not Found"),
            ("POST /nope", "", "404 Not Found"),
            ("POST /v1/unknown", "Authorization: Bearer secret\r\n", "404 Not Found"),
        ];
        let requests: Vec<_> = cases
            .iter()
            .map(|(route, auth, _)| format!(
                "{route} HTTP/1.1\r\n{auth}Content-Length: 33554432\r\n\r\n"
            ))
            .collect();
        let responses = serve_raw(config, PanicFixture { panics: 0 }, &requests);
        for ((route, _, status), response) in cases.into_iter().zip(responses) {
            assert!(response.starts_with(&format!("HTTP/1.1 {status}")), "{route}: {response}");
        }
    }

    #[test]
    fn trickled_body_exceeds_the_total_deadline() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let mut client = TcpStream::connect(addr).unwrap();
        client.set_read_timeout(Some(Duration::from_secs(2))).unwrap();
        let config = ServeConfig {
            body_grace: Duration::from_millis(100),
            body_min_bytes_per_sec: NonZeroUsize::new(1_000).unwrap(),
            ..Default::default()
        };
        assert_eq!(config.body_timeout(100), Duration::from_millis(200));
        serve_connections(listener.incoming().take(1), PanicFixture { panics: 0 }, config).unwrap();

        client.write_all(b"POST /v1/completions HTTP/1.1\r\nContent-Length: 100\r\n\r\n{").unwrap();
        let start = Instant::now();
        let mut writer = client.try_clone().unwrap();
        let trickle = std::thread::spawn(move || {
            for _ in 0..40 {
                std::thread::sleep(Duration::from_millis(25));
                if writer.write_all(b" ").is_err() {
                    break;
                }
            }
        });
        let mut response = String::new();
        client.read_to_string(&mut response).unwrap();
        assert!(response.starts_with("HTTP/1.1 408 Request Timeout"), "{response}");
        assert!(response.contains("request body timed out"), "{response}");
        assert!(start.elapsed() < Duration::from_millis(800));
        trickle.join().unwrap();
    }

    #[test]
    fn peer_ips_have_independent_connection_limits() {
        let counts = Arc::new(Mutex::new(HashMap::new()));
        let first = "192.0.2.1".parse().unwrap();
        let second = "192.0.2.2".parse().unwrap();
        let held = PeerConnectionSlot::acquire(&counts, first, 1).unwrap();
        assert!(PeerConnectionSlot::acquire(&counts, first, 1).is_none());
        let other = PeerConnectionSlot::acquire(&counts, second, 1).unwrap();
        drop(held);
        assert!(PeerConnectionSlot::acquire(&counts, first, 1).is_some());
        drop(other);
        assert!(counts.lock().unwrap().is_empty());
    }

    #[test]
    fn loopback_connections_are_exempt_from_the_peer_limit() {
        let config = ServeConfig { max_connections_per_ip: 0, ..Default::default() };
        let responses = serve_raw(config, PanicFixture { panics: 0 }, &[get("/health", "")]);
        assert!(responses[0].starts_with("HTTP/1.1 200 OK"), "{}", responses[0]);
    }

    #[test]
    fn idle_connection_closes_on_first_byte_timeout() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let mut idle = TcpStream::connect(listener.local_addr().unwrap()).unwrap();
        idle.set_read_timeout(Some(Duration::from_secs(2))).unwrap();
        let config = ServeConfig {
            first_byte_timeout: Duration::from_millis(100),
            ..Default::default()
        };
        serve_connections(listener.incoming().take(1), PanicFixture { panics: 0 }, config).unwrap();

        let mut response = String::new();
        idle.read_to_string(&mut response).unwrap();
        assert!(response.starts_with("HTTP/1.1 408 Request Timeout"), "{response}");
        assert!(response.contains("first request byte timed out"), "{response}");
    }

    #[test]
    fn unauthorized_request_gets_401_before_waiting_for_body() {
        let config = ServeConfig { api_key: Some("secret".into()), ..Default::default() };
        let requests = [
            "POST /v1/chat/completions HTTP/1.1\r\nContent-Length: 33554432\r\n\r\n".into(),
            "POST /v1/completions HTTP/1.1\r\nContent-Length: 134217728\r\n\r\n".into(),
        ];
        for response in serve_raw(config, PanicFixture { panics: 0 }, &requests) {
            assert!(response.starts_with("HTTP/1.1 401 Unauthorized"), "{response}");
            assert!(response.contains("authentication_error"), "{response}");
        }
    }

    #[test]
    fn execution_header_is_sent_on_every_response() {
        let label = "mode=exact; dense=fp8; reordered-ops=none";
        let config = ServeConfig { execution: Some(label.into()), ..Default::default() };
        let r = serve_raw(config, PanicFixture { panics: 0 }, &[get("/health", ""), chat_request()]);
        for response in &r {
            assert!(response.contains(&format!("X-Bare-Execution: {label}\r\n")), "{response}");
        }
        let r = serve_raw(ServeConfig::default(), PanicFixture { panics: 0 }, &[get("/health", "")]);
        assert!(!r[0].contains("X-Bare-Execution"), "{}", r[0]);
        assert!(validate_execution(label).is_ok());
        assert!(validate_execution("mode=exact\r\nX-Evil: 1").is_err());
        assert!(validate_execution("").is_err());
    }

    #[test]
    fn cors_headers_are_opt_in() {
        let preflight = String::from("OPTIONS /v1/chat/completions HTTP/1.1\r\nOrigin: http://localhost:3000\r\n\r\n");
        let r = serve_raw(ServeConfig::default(), PanicFixture { panics: 0 }, &[get("/health", ""), preflight.clone(), chat_request()]);
        assert!(r[0].starts_with("HTTP/1.1 200 OK"));
        assert!(r[1].starts_with("HTTP/1.1 405 Method Not Allowed"), "{}", r[1]);
        for response in &r {
            assert!(!response.contains("Access-Control-Allow-"), "{response}");
        }

        let cors = ServeConfig { cors_origin: Some("http://localhost:3000".into()), ..Default::default() };
        let r = serve_raw(cors, PanicFixture { panics: 0 }, &[get("/health", ""), preflight, chat_request()]);
        assert!(r[1].starts_with("HTTP/1.1 204 No Content"), "{}", r[1]);
        for response in &r {
            assert!(response.contains("Access-Control-Allow-Origin: http://localhost:3000\r\n"), "{response}");
            assert!(response.contains("Vary: Origin\r\n"), "{response}");
        }
        let any = ServeConfig { cors_origin: Some("*".into()), ..Default::default() };
        let r = serve_raw(any, PanicFixture { panics: 0 }, &[get("/health", "")]);
        assert!(r[0].contains("Access-Control-Allow-Origin: *\r\n") && !r[0].contains("Vary:"));
    }

    #[test]
    fn backend_panic_fails_one_request_and_the_server_keeps_serving() {
        let r = serve_raw(ServeConfig::default(), PanicFixture { panics: 1 }, &[chat_request(), chat_request()]);
        assert!(r[0].starts_with("HTTP/1.1 500 Internal Server Error"), "{}", r[0]);
        assert!(r[1].starts_with("HTTP/1.1 200 OK"), "{}", r[1]);
        let body: Value = serde_json::from_str(r[1].split_once("\r\n\r\n").unwrap().1).unwrap();
        assert_eq!(body["choices"][0]["message"]["content"], "pong");
    }
}

/// Multi-model fixtures shared by the routing tests in this crate.
#[cfg(test)]
pub(crate) mod test_support {
    use super::*;
    use super::tests::{parse_raw, status_of, PanicFixture};
    use std::sync::Mutex;

    /// `requested_model` of every request a fixture ran, in order.
    pub(crate) type SeenModels = Arc<Mutex<Vec<Option<String>>>>;

    /// Base model plus two LoRA adapters; records each request's `requested_model` and
    /// streams it back as content.
    pub(crate) struct LoraFixture {
        pub seen: SeenModels,
    }

    impl InferenceBackend for LoraFixture {
        fn model_id(&self) -> &str {
            "base-model"
        }
        fn listed_models(&self) -> Vec<ServedModelInfo> {
            vec![
                ServedModelInfo { id: "base-model".into(), root: None, parent: None },
                ServedModelInfo {
                    id: "coder".into(),
                    root: Some("/loras/coder".into()),
                    parent: Some("base-model".into()),
                },
                ServedModelInfo {
                    id: "writer".into(),
                    root: Some("/loras/writer".into()),
                    parent: Some("base-model".into()),
                },
            ]
        }
        fn count_tokens(&mut self, params: &GenerateParams) -> Result<usize, String> {
            self.seen.lock().unwrap().push(params.requested_model.clone());
            Ok(5)
        }
        fn generate_stream(
            &mut self,
            params: &GenerateParams,
            on_event: &mut dyn FnMut(StreamEvent) -> bool,
        ) -> Result<GenerateStats, String> {
            self.seen.lock().unwrap().push(params.requested_model.clone());
            let echo = params.requested_model.clone().unwrap_or_else(|| "<none>".into());
            on_event(StreamEvent::Start { prompt_tokens: 3, cached_tokens: 0 });
            on_event(StreamEvent::Content(format!("ran {echo}")));
            Ok(GenerateStats { prompt_tokens: 3, completion_tokens: 2, ..Default::default() })
        }
    }

    /// Single listed model whose own resolver is stricter than the connection-side
    /// catalog: exercises the worker's authoritative `resolve_requested_model` check.
    pub(crate) struct StrictSingle;

    impl InferenceBackend for StrictSingle {
        fn model_id(&self) -> &str {
            "only"
        }
        fn resolve_requested_model(&self, requested: Option<&str>) -> Result<String, String> {
            match requested.map(str::trim).filter(|s| !s.is_empty()) {
                None | Some("only") => Ok("only".into()),
                Some(other) => Err(format!("{MODEL_NOT_FOUND_PREFIX} LoRA adapter {other:?} is not loaded")),
            }
        }
        fn count_tokens(&mut self, _params: &GenerateParams) -> Result<usize, String> {
            panic!("count_tokens must not run for an unknown model");
        }
        fn generate_stream(
            &mut self,
            params: &GenerateParams,
            on_event: &mut dyn FnMut(StreamEvent) -> bool,
        ) -> Result<GenerateStats, String> {
            assert_ne!(params.requested_model.as_deref(), Some("ghost"), "unknown model reached the backend");
            on_event(StreamEvent::Content("ok".into()));
            Ok(GenerateStats::default())
        }
    }

    /// Serves one raw HTTP request on an ephemeral port and returns (status line, body).
    pub(crate) fn exchange(
        backend: impl BatchInferenceBackend + Send + 'static,
        method: &str,
        path: &str,
        body: &str,
    ) -> (String, String) {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let server = std::thread::spawn(move || {
            serve_connections(listener.incoming().take(1), backend, ServeConfig::default()).unwrap();
        });
        let mut client = TcpStream::connect(addr).unwrap();
        client.set_read_timeout(Some(std::time::Duration::from_secs(10))).unwrap();
        write!(client, "{method} {path} HTTP/1.1\r\nConnection: close\r\nContent-Length: {}\r\n\r\n{body}", body.len()).unwrap();
        let mut response = String::new();
        client.read_to_string(&mut response).unwrap();
        server.join().unwrap();
        let (head, body) = response.split_once("\r\n\r\n").unwrap();
        (head.lines().next().unwrap().to_owned(), body.to_owned())
    }

    pub(crate) fn lora() -> (LoraFixture, SeenModels) {
        let seen = Arc::new(Mutex::new(Vec::new()));
        (LoraFixture { seen: seen.clone() }, seen)
    }

    /// JSON payloads of the `data:` lines of an SSE body (excluding `[DONE]`).
    pub(crate) fn sse_payloads(body: &str) -> Vec<Value> {
        body.lines()
            .filter_map(|l| l.strip_prefix("data: "))
            .filter(|d| *d != "[DONE]")
            .map(|d| serde_json::from_str(d).unwrap())
            .collect()
    }

    /// Reads exactly one HTTP response using `Content-Length`, so it never waits
    /// for EOF and can be called repeatedly on a persistent connection.
    pub(crate) fn read_one_response(stream: &mut TcpStream) -> (String, String) {
        let mut head = Vec::new();
        let mut byte = [0u8; 1];
        while !head.ends_with(b"\r\n\r\n") {
            assert_eq!(stream.read(&mut byte).unwrap(), 1, "connection closed mid-headers");
            head.push(byte[0]);
        }
        let head = String::from_utf8(head).unwrap();
        let len: usize = head
            .lines()
            .find_map(|line| line.strip_prefix("Content-Length: "))
            .expect("response must carry Content-Length")
            .trim()
            .parse()
            .unwrap();
        let mut body = vec![0u8; len];
        stream.read_exact(&mut body).unwrap();
        (head, String::from_utf8(body).unwrap())
    }

    mod checkpoint_http {
        use super::read_one_response;
        use crate::checkpoints::*;
        use crate::*;
        use std::thread;

        const SAVE: &str = r#"{"tag":"snap","tier":"kv_restore","pin":true}"#;
        const SELECT: &str = r#"{"selector":{"tag":"snap"}}"#;
        const RESTORE: &str = r#"{"selector":{"id":7},"min_tier":"kv_restore"}"#;
        const AUTH: &str = "Authorization: Bearer secret\r\n";
        const ROUTES: [(&str, &str, &str); 5] = [
            ("POST", "", SAVE),
            ("GET", "", ""),
            ("POST", "/verify", SELECT),
            ("POST", "/restore", RESTORE),
            ("POST", "/unpin", SELECT),
        ];

        fn config() -> ServeConfig {
            ServeConfig { api_key: Some("secret".into()), ..Default::default() }
        }

        fn sockets<B: BatchInferenceBackend + Send + 'static>(
            backend: B, config: ServeConfig, count: usize,
        ) -> Vec<TcpStream> {
            let listener = TcpListener::bind("127.0.0.1:0").unwrap();
            let mut clients = Vec::new();
            let mut accepted = Vec::new();
            for _ in 0..count {
                let client = TcpStream::connect(listener.local_addr().unwrap()).unwrap();
                client.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
                clients.push(client);
                accepted.push(Ok(listener.accept().unwrap().0));
            }
            serve_connections(accepted, backend, config).unwrap();
            clients
        }

        fn send(client: &mut TcpStream, method: &str, suffix: &str, body: &str, auth: &str) {
            write!(client, "{method} /v1/bare/checkpoints{suffix} HTTP/1.1\r\n{auth}Content-Length: {}\r\n\r\n{body}", body.len()).unwrap();
        }

        fn response(client: &mut TcpStream, status: &str) -> Value {
            let (head, body) = read_one_response(client);
            assert!(head.starts_with(&format!("HTTP/1.1 {status}\r\n")), "{head}{body}");
            assert!(head.contains("Cache-Control: no-store\r\n"), "{head}");
            assert!(head.contains("Content-Type: application/json\r\n"), "{head}");
            if !status.starts_with('2') {
                assert!(head.contains("Connection: close"), "{head}");
            }
            serde_json::from_str(&body).unwrap()
        }

        #[derive(Default)]
        struct Mock {
            calls: Arc<AtomicUsize>,
            saved: Option<CheckpointSummaryDto>,
            error: Option<CheckpointError>,
        }

        impl Mock {
            fn record(&self) -> Result<(), CheckpointError> {
                self.calls.fetch_add(1, Ordering::SeqCst);
                self.error.clone().map_or(Ok(()), Err)
            }
        }

        impl InferenceBackend for Mock {
            fn model_id(&self) -> &str { "mock" }
            fn generate_stream(&mut self, _: &GenerateParams, _: &mut dyn FnMut(StreamEvent) -> bool)
                -> Result<GenerateStats, String> {
                unreachable!()
            }
            fn save_checkpoint(&mut self, req: &SaveCheckpointRequest)
                -> Result<SaveCheckpointResponse, CheckpointError> {
                self.record()?;
                let checkpoint = CheckpointSummaryDto {
                    id: 7, parent_id: None, tag: req.tag.clone(), tier: req.tier,
                    created_unix_ms: 123, committed_tokens: 8, stored_bytes: 4096, pinned: req.pin,
                };
                self.saved = Some(checkpoint.clone());
                Ok(SaveCheckpointResponse { checkpoint, written_bytes: 4096 })
            }
            fn list_checkpoints(&self) -> Result<Vec<CheckpointSummaryDto>, CheckpointError> {
                self.record()?;
                Ok(self.saved.iter().cloned().collect())
            }
            fn verify_checkpoint(&self, selector: &CheckpointSelectorDto)
                -> Result<VerifyCheckpointResponse, CheckpointError> {
                self.record()?;
                assert_eq!(selector, &CheckpointSelectorDto::Tag("snap".into()));
                Ok(VerifyCheckpointResponse {
                    id: 7, valid: true, pages_checked: 1, bytes_checked: 4096, error: None,
                })
            }
            fn restore_checkpoint(&mut self, req: &RestoreCheckpointRequest)
                -> Result<RestoreCheckpointResponse, CheckpointError> {
                self.record()?;
                assert_eq!(req.selector, CheckpointSelectorDto::Id(7));
                Ok(RestoreCheckpointResponse {
                    id: 7, tier: req.min_tier, restored_tokens: 8, reprefill_tokens: 0,
                })
            }
            fn unpin_checkpoint(&mut self, selector: &CheckpointSelectorDto) -> Result<(), CheckpointError> {
                self.record()?;
                assert_eq!(selector, &CheckpointSelectorDto::Tag("snap".into()));
                self.saved.take();
                Ok(())
            }
        }

        #[test]
        fn default_backend_rejects_all_routes() {
            let clients = sockets(super::PanicFixture { panics: 0 }, config(), ROUTES.len());
            for (mut c, (method, path, body)) in clients.into_iter().zip(ROUTES) {
                send(&mut c, method, path, body, AUTH);
                assert_eq!(response(&mut c, "501 Not Implemented"), json!({"error":{"code":"unsupported"}}));
            }
        }

        #[test]
        fn authenticated_round_trip_on_one_connection() {
            let mut c = sockets(Mock::default(), config(), 1).pop().unwrap();
            let summary = json!({"id":7,"tag":"snap","tier":"kv_restore","pinned":true,
                "created_unix_ms":123,"committed_tokens":8,"stored_bytes":4096});
            let expected = [
                json!({"checkpoint":summary,"written_bytes":4096}),
                json!({"checkpoints":[summary]}),
                json!({"id":7,"valid":true,"pages_checked":1,"bytes_checked":4096}),
                json!({"id":7,"tier":"kv_restore","restored_tokens":8,"reprefill_tokens":0}),
                json!({"unpinned":true}),
            ];
            for ((method, path, body), expected) in ROUTES.into_iter().zip(expected) {
                let save = method == "POST" && path.is_empty();
                if save {
                    write!(c, "POST /v1/bare/checkpoints HTTP/1.1\r\n{AUTH}Transfer-Encoding: chunked\r\n\r\n{:x}\r\n{body}\r\n0\r\n\r\n", body.len()).unwrap();
                } else {
                    send(&mut c, method, path, body, AUTH);
                }
                let status = if save { "201 Created" } else { "200 OK" };
                assert_eq!(response(&mut c, status), expected);
            }
            send(&mut c, "GET", "", "", AUTH);
            assert_eq!(response(&mut c, "200 OK"), json!({"checkpoints":[]}));
        }

        #[test]
        fn bad_requests_never_reach_backend() {
            let mock = Mock::default();
            let calls = mock.calls.clone();
            for (method, path, body) in ROUTES {
                if method != "POST" { continue; }
                let invalid = if path == "/restore" {
                    body.replace(r#""id":7"#, r#""tag":"../bad""#)
                } else {
                    body.replace("snap", "../bad")
                };
                for bad in [invalid, body.replacen('{', r#"{"extra":1,"#, 1), "{".into()] {
                    let backend = Mock { calls: calls.clone(), ..Default::default() };
                    let mut c = sockets(backend, config(), 1).pop().unwrap();
                    send(&mut c, method, path, &bad, AUTH);
                    let result = response(&mut c, BAD_REQUEST);
                    if bad.contains("../bad") {
                        assert_eq!(result["error"]["code"], "invalid_tag");
                    }
                }
            }
            assert_eq!(calls.load(Ordering::SeqCst), 0);
        }

        #[test]
        fn missing_or_incorrect_bearer_is_rejected() {
            let backend = Mock::default();
            let calls = backend.calls.clone();
            let mut clients = sockets(backend, config(), ROUTES.len() * 2);
            for (method, path, body) in ROUTES {
                for auth in ["", "Authorization: Bearer wrong\r\n"] {
                    let mut c = clients.pop().unwrap();
                    send(&mut c, method, path, body, auth);
                    response(&mut c, "401 Unauthorized");
                }
            }
            assert_eq!(calls.load(Ordering::SeqCst), 0);
        }

        #[test]
        fn typed_error_status_and_body() {
            use CheckpointError::*;
            for (error, status) in [
                (Unsupported, "501 Not Implemented"),
                (InvalidTag("tag".into()), BAD_REQUEST),
                (NotFound("gone".into()), "404 Not Found"),
                (Busy("running".into()), "409 Conflict"),
                (Incompatible("layout".into()), "409 Conflict"),
                (Integrity("page".into()), "422 Unprocessable Entity"),
                (Io("disk".into()), "500 Internal Server Error"),
            ] {
                let backend = Mock { error: Some(error.clone()), ..Default::default() };
                let mut c = sockets(backend, config(), 1).pop().unwrap();
                send(&mut c, "GET", "", "", AUTH);
                assert_eq!(response(&mut c, status), json!({"error":error}));
            }
        }

        #[test]
        fn unread_bodies_force_close() {
            let config = ServeConfig { max_body_bytes: 4, ..config() };
            let mut clients = sockets(Mock::default(), config, 2);
            let mut c = clients.pop().unwrap();
            send(&mut c, "POST", "", SAVE, AUTH);
            response(&mut c, PAYLOAD_TOO_LARGE);
            let mut c = clients.pop().unwrap();
            write!(c, "POST /v1/bare/checkpoints HTTP/1.1\r\n{AUTH}Transfer-Encoding: chunked\r\n\r\nbad-size\r\n").unwrap();
            response(&mut c, BAD_REQUEST);
        }

        struct Joining {
            events: mpsc::Sender<(&'static str, thread::ThreadId)>,
            release: mpsc::Receiver<()>,
        }

        impl Joining {
            fn event(&self, label: &'static str) {
                self.events.send((label, thread::current().id())).unwrap();
            }
        }
        impl BatchInferenceBackend for Joining {
            fn model_id(&self) -> &str { "joining" }
            fn max_batch_size(&self) -> usize { 2 }
            fn run_batch(&mut self, _: Vec<BatchRequest>) { unreachable!() }
            fn run_batch_joinable(
                &mut self, jobs: Vec<BatchRequest>,
                next: &mut dyn FnMut(&Self, Duration) -> Option<BatchRequest>,
            ) {
                self.event("generation");
                assert!(next(self, Duration::from_secs(3)).is_none());
                self.event("barrier");
                self.release.recv_timeout(Duration::from_secs(3)).unwrap();
                for job in jobs {
                    job.finish(0, Ok(GenerateStats::default()));
                }
                self.event("finished");
            }
            fn list_checkpoints(&self) -> Result<Vec<CheckpointSummaryDto>, CheckpointError> {
                self.event("list");
                Ok(vec![])
            }
        }

        #[test]
        fn checkpoint_waits_for_joinable_generation_on_same_worker() {
            let (events, rx) = mpsc::channel();
            let (tx, release) = mpsc::channel();
            let mut clients = sockets(Joining { events, release }, config(), 2);
            let mut gen_client = clients.pop().unwrap();
            let mut admin = clients.pop().unwrap();
            let body = r#"{"prompt":"hello","max_tokens":1}"#;
            write!(gen_client, "POST /v1/completions HTTP/1.1\r\n{AUTH}Content-Length: {}\r\n\r\n{body}", body.len()).unwrap();
            let event = || rx.recv_timeout(Duration::from_secs(4)).unwrap();
            let (label, worker) = event();
            assert_eq!(label, "generation");
            send(&mut admin, "GET", "", "", AUTH);
            assert_eq!(event(), ("barrier", worker));
            assert!(rx.try_recv().is_err());
            tx.send(()).unwrap();
            assert_eq!(event(), ("finished", worker));
            assert_eq!(event(), ("list", worker));
            assert_eq!(response(&mut admin, "200 OK"), json!({"checkpoints":[]}));
            assert!(read_one_response(&mut gen_client).0.starts_with("HTTP/1.1 200 OK"));
        }
    }

    fn health_server(config: ServeConfig) -> (std::net::SocketAddr, std::thread::JoinHandle<()>) {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let server = std::thread::spawn(move || {
            serve_connections(listener.incoming().take(1), PanicFixture { panics: 0 }, config).unwrap();
        });
        (addr, server)
    }

    fn chunked(body: &str) -> Vec<u8> {
        format!("POST /v1/x HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\n{body}").into_bytes()
    }

    #[test]
    fn chunked_bodies_decode_with_extensions_and_trailers() {
        for (raw, expected) in [
            ("0\r\n\r\n", ""),
            ("4\r\nWiki\r\n5\r\npedia\r\n0\r\n\r\n", "Wikipedia"),
            ("4;a=b\r\nWiki\r\n5 ; c=\"d\"\r\npedia\r\n0;last\r\n\r\n", "Wikipedia"),
            ("004\r\nWiki\r\n00\r\nX-Sum: 1\r\nContent-Length: 99\r\n\r\n", "Wiki"),
            ("a\r\n0123456789\r\nA\r\n\r\n0\r\n\r\nabc\r\n0\r\n\r\n", "0123456789\r\n0\r\n\r\nabc"),
        ] {
            let (head, body) = parse_raw(&chunked(raw), 1024).ok().unwrap();
            assert!(head.chunked);
            assert_eq!(std::str::from_utf8(&body).unwrap(), expected, "{raw:?}");
        }
        for coding in ["Chunked", "CHUNKED", "  chunked  "] {
            let raw = format!("POST / HTTP/1.1\r\ntransfer-encoding:{coding}\r\n\r\n2\r\nhi\r\n0\r\n\r\n");
            assert_eq!(parse_raw(raw.as_bytes(), 2).ok().unwrap().1, b"hi", "{coding:?}");
        }
        // Decoding stops exactly after the trailers, where the next request begins.
        let mut reader = std::io::Cursor::new(&b"2\r\nhi\r\n0\r\nA: b\r\n\r\nGET /"[..]);
        let mut admitted = Vec::new();
        assert_eq!(read_chunked_body(&mut reader, 9, |_, n| admitted.push(n)).unwrap(), b"hi");
        assert_eq!(admitted, [2]);
        let mut rest = String::new();
        reader.read_to_string(&mut rest).unwrap();
        assert_eq!(rest, "GET /");
    }

    #[test]
    fn unsupported_or_ambiguous_transfer_encodings_are_rejected() {
        for coding in ["gzip", "gzip, chunked", "chunked, gzip", "chunked, chunked", "identity", "", "xchunked"] {
            let raw = format!("POST / HTTP/1.1\r\nTransfer-Encoding: {coding}\r\n\r\n0\r\n\r\n");
            assert_eq!(status_of(raw.as_bytes(), 1024), "501 Not Implemented", "{coding:?}");
        }
        for (headers, status) in [
            ("Transfer-Encoding: gzip\r\nTransfer-Encoding: chunked", "501 Not Implemented"),
            ("Transfer-Encoding: chunked\r\nTransfer-Encoding: chunked", "501 Not Implemented"),
            ("Transfer-Encoding: chunked\r\nContent-Length: 5", BAD_REQUEST),
            ("Content-Length: 5\r\nTransfer-Encoding: chunked", BAD_REQUEST),
            ("Content-Length: 0\r\nTransfer-Encoding: gzip", BAD_REQUEST),
        ] {
            let raw = format!("POST / HTTP/1.1\r\n{headers}\r\n\r\n0\r\n\r\n");
            assert_eq!(status_of(raw.as_bytes(), 1024), status, "{headers:?}");
        }
        assert_eq!(status_of(b"POST / HTTP/1.0\r\nTransfer-Encoding: chunked\r\n\r\n0\r\n\r\n", 9), BAD_REQUEST);
    }

    #[test]
    fn malformed_chunks_are_rejected() {
        for raw in [
            "",
            "\r\n",
            "4",
            "4\r\nWi",
            "4\r\nWiki",
            "4\r\nWiki\r\n",
            "4\r\nWiki\r\n0\r\n",
            "4\nWiki\r\n0\r\n\r\n",
            "4\r\nWiki\n0\r\n\r\n",
            "4\r\nWiki\r\n0\n\r\n",
            "4\r\nWiki\r\n0\r\n\n",
            "4\r\nWikipedia\r\n0\r\n\r\n",
            "+4\r\nWiki\r\n0\r\n\r\n",
            "-4\r\nWiki\r\n0\r\n\r\n",
            "0x4\r\nWiki\r\n0\r\n\r\n",
            " 4\r\nWiki\r\n0\r\n\r\n",
            "4 \r\nWiki\r\n0\r\n\r\n",
            "4 4\r\nWiki\r\n0\r\n\r\n",
            ";x\r\n\r\n",
            "4;a\rb\r\nWiki\r\n0\r\n\r\n",
            "g\r\nWiki\r\n0\r\n\r\n",
            "0\r\nno-colon\r\n\r\n",
        ] {
            assert_eq!(status_of(&chunked(raw), 1024), BAD_REQUEST, "{raw:?}");
        }
        let long_extension = format!("1;{}\r\na\r\n0\r\n\r\n", "x".repeat(MAX_CHUNK_LINE_BYTES));
        assert_eq!(status_of(&chunked(&long_extension), 1024), BAD_REQUEST);
        let many = format!("0\r\n{}\r\n", "A: b\r\n".repeat(MAX_HEADER_COUNT + 1));
        assert_eq!(status_of(&chunked(&many), 1024), HEADERS_TOO_LARGE);
        let long = format!("0\r\nA: {}\r\n\r\n", "b".repeat(MAX_HEADER_BYTES));
        assert_eq!(status_of(&chunked(&long), 1024), HEADERS_TOO_LARGE);
    }

    #[test]
    fn oversized_chunks_are_rejected_before_their_data() {
        // No chunk data follows, so only an immediate rejection yields 413.
        for raw in [
            "401\r\n",
            "ffffffffffffffff\r\n",
            "ffffffffffffffffffffffffffffffff\r\n",
            "3ff\r\n",
        ] {
            let expected = if raw == "3ff\r\n" { BAD_REQUEST } else { PAYLOAD_TOO_LARGE };
            assert_eq!(status_of(&chunked(raw), 1024), expected, "{raw:?}");
        }
        assert_eq!(status_of(&chunked("4\r\nWiki\r\n5\r\n"), 8), PAYLOAD_TOO_LARGE);
        assert_eq!(status_of(&chunked("4\r\nWiki\r\n4\r\npedi\r\n0\r\n\r\n"), 8), "ok");
        assert_eq!(status_of(&chunked("1\r\n"), 0), PAYLOAD_TOO_LARGE);
    }

    #[test]
    fn chunked_posts_reuse_the_connection() {
        let (addr, server) = health_server(ServeConfig {
            keep_alive_timeout: Duration::from_secs(2),
            ..Default::default()
        });
        let mut client = TcpStream::connect(addr).unwrap();
        client.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
        // Both requests and a third are pipelined, so a framing error would desynchronize them.
        for (path, body) in [
            ("/v1/chat/completions", json!({"messages":[{"role":"user","content":"ping"}]})),
            ("/v1/responses", json!({"input":"ping"})),
        ] {
            let body = body.to_string();
            let (first, second) = body.split_at(10);
            write!(
                client,
                "POST {path} HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\n{:x}\r\n{first}\r\n{:X};x=1\r\n{second}\r\n0\r\nX-T: 1\r\n\r\n",
                first.len(),
                second.len()
            )
            .unwrap();
        }
        client.write_all(b"GET /health HTTP/1.1\r\nConnection: close\r\n\r\n").unwrap();
        for _ in 0..2 {
            let (head, body) = read_one_response(&mut client);
            assert!(head.starts_with("HTTP/1.1 200 OK"), "{head}{body}");
            assert!(head.contains("Connection: keep-alive"), "{head}");
            assert!(body.contains("pong"), "{body}");
        }
        assert_eq!(read_one_response(&mut client).1, r#"{"status":"ok"}"#);
        server.join().unwrap();
    }

    #[test]
    fn rejected_chunked_requests_close_the_connection() {
        let config = || ServeConfig { max_body_bytes: 64, api_key: Some("secret".into()), ..Default::default() };
        let auth = "x-api-key: secret\r\nTransfer-Encoding: chunked\r\n";
        for (request, status) in [
            (format!("POST /v1/responses HTTP/1.1\r\n{auth}\r\n41\r\n"), "413"),
            (format!("POST /v1/responses HTTP/1.1\r\n{auth}\r\nzz\r\n"), "400"),
            (format!("POST /v1/responses HTTP/1.1\r\n{auth}Content-Length: 5\r\n\r\n0\r\n\r\n"), "400"),
            ("POST /v1/responses HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\n0\r\n\r\n".into(), "401"),
            (format!("POST /nope HTTP/1.1\r\n{auth}\r\n0\r\n\r\n"), "404"),
            (format!("GET /health HTTP/1.1\r\n{auth}\r\n0\r\n\r\n"), "200"),
        ] {
            let (addr, server) = health_server(config());
            let mut client = TcpStream::connect(addr).unwrap();
            client.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
            // A smuggled second request must never be answered.
            write!(client, "{request}GET /health HTTP/1.1\r\n\r\n").unwrap();
            let mut response = String::new();
            client.read_to_string(&mut response).unwrap();
            assert!(response.starts_with(&format!("HTTP/1.1 {status}")), "{request}: {response}");
            assert!(response.contains("Connection: close"), "{response}");
            assert_eq!(response.matches("HTTP/1.1 ").count(), 1, "{response}");
            server.join().unwrap();
        }
    }

    #[test]
    fn trickled_chunks_exceed_the_deadline() {
        // Trickling whole chunks, chunk data, and an endless size line must all time out.
        for (prefix, piece) in [("", "1\r\n \r\n"), ("64\r\n", " "), ("1;", "x")] {
            let config = ServeConfig {
                body_grace: Duration::from_millis(100),
                body_min_bytes_per_sec: NonZeroUsize::new(1_000).unwrap(),
                ..Default::default()
            };
            let (addr, server) = health_server(config);
            let mut client = TcpStream::connect(addr).unwrap();
            client.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
            write!(client, "POST /v1/responses HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\n{prefix}").unwrap();
            let start = Instant::now();
            let mut writer = client.try_clone().unwrap();
            let trickle = std::thread::spawn(move || {
                for _ in 0..60 {
                    std::thread::sleep(Duration::from_millis(25));
                    if writer.write_all(piece.as_bytes()).is_err() {
                        break;
                    }
                }
            });
            let mut response = String::new();
            client.read_to_string(&mut response).unwrap();
            assert!(response.starts_with("HTTP/1.1 408 Request Timeout"), "{response}");
            assert!(response.contains("request body timed out"), "{response}");
            assert!(start.elapsed() < Duration::from_millis(1200));
            trickle.join().unwrap();
            server.join().unwrap();
        }
    }

    #[test]
    fn keep_alive_reuses_one_tcp_stream_for_multiple_requests() {
        let config = ServeConfig {
            keep_alive_timeout: Duration::from_millis(600),
            max_requests_per_connection: 4,
            ..Default::default()
        };
        let (addr, server) = health_server(config);
        let mut client = TcpStream::connect(addr).unwrap();
        client.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
        for i in 0..3 {
            // No `Connection` header: HTTP/1.1 defaults to a persistent connection.
            client.write_all(b"GET /health HTTP/1.1\r\nHost: localhost\r\n\r\n").unwrap();
            let (head, body) = read_one_response(&mut client);
            assert!(head.starts_with("HTTP/1.1 200 OK"), "request {i}: {head}");
            assert!(head.contains("Connection: keep-alive"), "request {i}: {head}");
            assert!(head.contains("Content-Length: 15"), "request {i}: {head}");
            assert!(head.contains("Server-Timing: parse;dur="), "request {i}: {head}");
            assert_eq!(body, r#"{"status":"ok"}"#);
        }
        server.join().unwrap();
    }

    #[test]
    fn keep_alive_idle_timeout_closes_the_connection() {
        let config = ServeConfig { keep_alive_timeout: Duration::from_millis(150), ..Default::default() };
        let (addr, server) = health_server(config);
        let mut client = TcpStream::connect(addr).unwrap();
        client.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
        client.write_all(b"GET /health HTTP/1.1\r\n\r\n").unwrap();
        let (head, body) = read_one_response(&mut client);
        assert!(head.contains("Connection: keep-alive"), "{head}");
        assert_eq!(body, r#"{"status":"ok"}"#);
        let start = Instant::now();
        let mut byte = [0u8; 1];
        assert_eq!(client.read(&mut byte).unwrap(), 0, "idle connection must close cleanly");
        assert!(start.elapsed() >= Duration::from_millis(100));
        server.join().unwrap();
    }

    #[test]
    fn connection_close_and_http_1_0_disable_keep_alive() {
        for request in [
            &b"GET /health HTTP/1.1\r\nConnection: close\r\n\r\n"[..],
            &b"GET /health HTTP/1.0\r\n\r\n"[..],
            &b"GET /health HTTP/1.1\r\nConnection: keep-alive, close\r\n\r\n"[..],
        ] {
            let (addr, server) = health_server(ServeConfig::default());
            let mut client = TcpStream::connect(addr).unwrap();
            client.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
            client.write_all(request).unwrap();
            let (head, body) = read_one_response(&mut client);
            assert!(head.contains("Connection: close"), "{head}");
            assert_eq!(body, r#"{"status":"ok"}"#);
            let mut byte = [0u8; 1];
            assert_eq!(client.read(&mut byte).unwrap(), 0, "Connection: close must end the stream");
            server.join().unwrap();
        }
    }

    #[test]
    fn max_requests_per_connection_caps_reuse() {
        let config = ServeConfig {
            keep_alive_timeout: Duration::from_secs(2),
            max_requests_per_connection: 2,
            ..Default::default()
        };
        let (addr, server) = health_server(config);
        let mut client = TcpStream::connect(addr).unwrap();
        client.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
        client.write_all(b"GET /health HTTP/1.1\r\n\r\n").unwrap();
        let (head, _) = read_one_response(&mut client);
        assert!(head.contains("Connection: keep-alive"), "{head}");
        client.write_all(b"GET /health HTTP/1.1\r\n\r\n").unwrap();
        let (head, _) = read_one_response(&mut client);
        assert!(head.contains("Connection: close"), "final response must close: {head}");
        let mut byte = [0u8; 1];
        assert_eq!(client.read(&mut byte).unwrap(), 0);
        server.join().unwrap();
    }

    #[test]
    fn server_timing_header_reports_generation_stages() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let server = std::thread::spawn(move || {
            serve_connections(
                listener.incoming().take(1),
                PanicFixture { panics: 0 },
                ServeConfig::default(),
            )
            .unwrap();
        });
        let mut client = TcpStream::connect(addr).unwrap();
        client.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
        let body = json!({"messages":[{"role":"user","content":"ping"}]}).to_string();
        let request = format!(
            "POST /v1/chat/completions HTTP/1.1\r\nConnection: close\r\nContent-Length: {}\r\n\r\n{body}",
            body.len()
        );
        client.write_all(request.as_bytes()).unwrap();
        let (head, response_body) = read_one_response(&mut client);
        assert!(head.starts_with("HTTP/1.1 200 OK"), "{head}");
        let timing = head
            .lines()
            .find_map(|line| line.strip_prefix("Server-Timing: "))
            .expect("non-streaming responses carry Server-Timing");
        for stage in ["parse;dur=", "queue;dur=", "ttft;dur=", "decode;dur=", "total;dur="] {
            assert!(timing.contains(stage), "missing {stage} in {timing}");
        }
        assert!(serde_json::from_str::<Value>(&response_body).is_ok());
        server.join().unwrap();
    }
}

#[cfg(test)]
mod routing_tests {
    use super::test_support::*;
    use super::*;

    struct Single;
    impl InferenceBackend for Single {
        fn model_id(&self) -> &str {
            "fixture"
        }
        fn generate_stream(
            &mut self,
            _params: &GenerateParams,
            on_event: &mut dyn FnMut(StreamEvent) -> bool,
        ) -> Result<GenerateStats, String> {
            on_event(StreamEvent::Content("hi".into()));
            Ok(GenerateStats::default())
        }
    }

    #[test]
    fn models_list_is_unchanged_for_one_model_and_lists_loras() {
        let (status, body) = exchange(Single, "GET", "/v1/models", "");
        assert_eq!(status, "HTTP/1.1 200 OK");
        // Byte-for-byte the v0.5 body.
        let v05 = json!({
            "object": "list",
            "data": [{"id": "fixture", "object": "model", "owned_by": "bare"}]
        })
        .to_string();
        assert_eq!(body, v05);

        let (status, body) = exchange(lora().0, "GET", "/v1/models", "");
        assert_eq!(status, "HTTP/1.1 200 OK");
        let v: Value = serde_json::from_str(&body).unwrap();
        assert_eq!(v["object"], "list");
        assert_eq!(v["data"][0], json!({"id":"base-model","object":"model","owned_by":"bare"}));
        assert_eq!(
            v["data"][1],
            json!({"id":"coder","object":"model","owned_by":"bare","root":"/loras/coder","parent":"base-model"})
        );
        assert_eq!(v["data"][2]["id"], "writer");
        assert_eq!(v["data"].as_array().unwrap().len(), 3);
    }

    #[test]
    fn catalog_resolution_rules() {
        let (fixture, _) = lora();
        let listed = InferenceBackend::listed_models(&fixture);
        let r = |m: Option<&str>| resolve_from_catalog(&listed, "base-model", m);
        assert_eq!(r(None).unwrap(), "base-model");
        assert_eq!(r(Some("  ")).unwrap(), "base-model");
        assert_eq!(r(Some("coder")).unwrap(), "coder");
        assert_eq!(r(Some(" writer ")).unwrap(), "writer");
        assert_eq!(r(Some("/loras/coder")).unwrap(), "coder");
        let err = r(Some("ghost")).unwrap_err();
        assert!(err.starts_with(MODEL_NOT_FOUND_PREFIX), "{err}");
        // The trait default goes through the same catalog.
        assert!(InferenceBackend::resolve_requested_model(&fixture, Some("ghost")).is_err());
        assert_eq!(InferenceBackend::resolve_requested_model(&fixture, Some("coder")).unwrap(), "coder");
        // One model: any client-chosen name maps to it (v0.5 behaviour).
        assert_eq!(InferenceBackend::resolve_requested_model(&Single, Some("gpt-4o")).unwrap(), "fixture");
        assert_eq!(BatchInferenceBackend::resolve_requested_model(&Single, None).unwrap(), "fixture");
    }

    #[test]
    fn openai_routes_reject_invalid_token_limits() {
        for (path, field, base) in [
            ("/v1/chat/completions", "max_completion_tokens", json!({
                "messages": [{"role": "user", "content": "Hello"}],
                "max_tokens": 32,
            })),
            ("/v1/chat/completions", "max_tokens", json!({
                "messages": [{"role": "user", "content": "Hello"}],
                "max_completion_tokens": null,
            })),
            ("/v1/chat/completions", "max_tokens", json!({
                "messages": [{"role": "user", "content": "Hello"}],
                "max_completion_tokens": 100,
            })),
            ("/v1/completions", "max_tokens", json!({"prompt": "Hello"})),
        ] {
            for value in [json!(0), json!(-5), json!(1.5), json!("lots")] {
                for stream in [false, true] {
                    let mut request = base.clone();
                    request[field] = value.clone();
                    request["stream"] = json!(stream);
                    let (status, body) = exchange(Single, "POST", path, &request.to_string());
                    assert_eq!(status, "HTTP/1.1 400 Bad Request", "{body}");
                    let error: Value = serde_json::from_str(&body).unwrap();
                    assert_eq!(error["error"]["type"], "invalid_request_error");
                    assert_eq!(error["error"]["message"], format!("{field} must be a positive integer"));
                }
            }
        }
    }

    #[test]
    fn completion_accepts_null_token_limit_as_the_default() {
        let body = r#"{"prompt":"Hello","max_tokens":null}"#;
        let (_, max_tokens, _) = parse_completion_request(body.as_bytes(), &SamplingDefaults::default()).unwrap();
        assert_eq!(max_tokens, 512);
        let (status, response) = exchange(Single, "POST", "/v1/completions", body);
        assert_eq!(status, "HTTP/1.1 200 OK", "{response}");
    }

    #[test]
    fn completion_parse_errors_use_the_openai_envelope() {
        let (status, body) = exchange(Single, "POST", "/v1/completions", "{}");
        assert_eq!(status, "HTTP/1.1 400 Bad Request", "{body}");
        let error: Value = serde_json::from_str(&body).unwrap();
        assert_eq!(error["error"]["type"], "invalid_request_error");
        assert!(error["error"]["message"].as_str().unwrap().contains("prompt"));
    }

    #[test]
    fn openai_routes_thread_echo_and_404_the_model() {
        // Non-streaming chat on an adapter.
        let (backend, seen) = lora();
        let body = json!({"model":"coder","messages":[{"role":"user","content":"x"}]}).to_string();
        let (status, resp) = exchange(backend, "POST", "/v1/chat/completions", &body);
        assert_eq!(status, "HTTP/1.1 200 OK");
        let v: Value = serde_json::from_str(&resp).unwrap();
        assert_eq!((v["object"].as_str(), v["model"].as_str()), (Some("chat.completion"), Some("coder")));
        assert_eq!(v["choices"][0]["message"]["content"], "ran coder");
        assert_eq!(*seen.lock().unwrap(), vec![Some("coder".to_owned())]);

        // Streaming chat: every chunk echoes the adapter.
        let (backend, seen) = lora();
        let body = json!({"model":"writer","stream":true,"messages":[{"role":"user","content":"x"}]}).to_string();
        let (status, resp) = exchange(backend, "POST", "/v1/chat/completions", &body);
        assert_eq!(status, "HTTP/1.1 200 OK");
        let chunks = sse_payloads(&resp);
        assert!(!chunks.is_empty());
        assert!(chunks.iter().all(|c| c["model"] == "writer" && c["object"] == "chat.completion.chunk"), "{resp}");
        assert!(resp.contains("ran writer") && resp.ends_with("data: [DONE]\n\n"));
        assert_eq!(*seen.lock().unwrap(), vec![Some("writer".to_owned())]);

        // Completions: adapter, and no model -> base.
        let (backend, seen) = lora();
        let (status, resp) = exchange(backend, "POST", "/v1/completions", r#"{"model":"coder","prompt":"p"}"#);
        assert_eq!(status, "HTTP/1.1 200 OK");
        let v: Value = serde_json::from_str(&resp).unwrap();
        assert_eq!((v["object"].as_str(), v["model"].as_str()), (Some("text_completion"), Some("coder")));
        assert_eq!(*seen.lock().unwrap(), vec![Some("coder".to_owned())]);
        let (backend, seen) = lora();
        let (_, resp) = exchange(backend, "POST", "/v1/completions", r#"{"prompt":"p","stream":true}"#);
        assert!(sse_payloads(&resp).iter().all(|c| c["model"] == "base-model"), "{resp}");
        assert_eq!(*seen.lock().unwrap(), vec![None]);

        // Unknown adapter: 404 on every OpenAI route, streaming included (before any
        // SSE header), and the backend never runs.
        for (path, body) in [
            ("/v1/chat/completions", json!({"model":"ghost","messages":[{"role":"user","content":"x"}]})),
            ("/v1/chat/completions", json!({"model":"ghost","stream":true,"messages":[{"role":"user","content":"x"}]})),
            ("/v1/completions", json!({"model":"ghost","prompt":"p"})),
            ("/v1/completions", json!({"model":"ghost","prompt":"p","stream":true})),
        ] {
            let (backend, seen) = lora();
            let (status, resp) = exchange(backend, "POST", path, &body.to_string());
            assert_eq!(status, "HTTP/1.1 404 Not Found", "{path} {body}");
            let v: Value = serde_json::from_str(&resp).unwrap();
            assert_eq!(v["error"]["type"], "model_not_found");
            assert_eq!(v["error"]["code"], "model_not_found");
            assert!(v["error"]["message"].as_str().unwrap().contains("ghost"));
            assert!(seen.lock().unwrap().is_empty());
        }
    }

    #[test]
    fn worker_side_resolution_is_authoritative() {
        // The single-model catalog lets "ghost" through; the backend's resolver rejects it
        // on the worker, which still yields 404 for a non-streaming request.
        let body = json!({"model":"ghost","messages":[{"role":"user","content":"x"}]}).to_string();
        let (status, resp) = exchange(StrictSingle, "POST", "/v1/chat/completions", &body);
        assert_eq!(status, "HTTP/1.1 404 Not Found");
        let v: Value = serde_json::from_str(&resp).unwrap();
        assert_eq!(v["error"]["type"], "model_not_found");
        // Streaming: headers are already out, so the error arrives as an SSE event.
        let body = json!({"model":"ghost","stream":true,"messages":[{"role":"user","content":"x"}]}).to_string();
        let (status, resp) = exchange(StrictSingle, "POST", "/v1/chat/completions", &body);
        assert_eq!(status, "HTTP/1.1 200 OK");
        let events = sse_payloads(&resp);
        assert_eq!(events.last().unwrap()["error"]["type"], "model_not_found", "{resp}");
        // A known name still works.
        let body = json!({"model":"only","messages":[{"role":"user","content":"x"}]}).to_string();
        let (status, resp) = exchange(StrictSingle, "POST", "/v1/chat/completions", &body);
        assert_eq!(status, "HTTP/1.1 200 OK");
        assert_eq!(serde_json::from_str::<Value>(&resp).unwrap()["model"], "only");
    }
}

#[cfg(test)]
mod sampling_defaults_tests {
    use super::*;

    type Sampled = (f32, f32, usize, f32, f32, f32);
    type Seen = Arc<Mutex<Vec<Sampled>>>;
    type Reply = (String, String, Vec<Sampled>);

    /// Records the resolved sampling of every generation it runs.
    struct Recorder(Seen);

    impl InferenceBackend for Recorder {
        fn model_id(&self) -> &str {
            "fixture"
        }
        fn generate_stream(
            &mut self,
            p: &GenerateParams,
            on_event: &mut dyn FnMut(StreamEvent) -> bool,
        ) -> Result<GenerateStats, String> {
            self.0.lock().unwrap().push((p.temperature, p.top_p, p.top_k, p.min_p, p.presence_penalty, p.repetition_penalty));
            on_event(StreamEvent::Start { prompt_tokens: 1, cached_tokens: 0 });
            on_event(StreamEvent::Content("ok".into()));
            Ok(GenerateStats { prompt_tokens: 1, completion_tokens: 1, finish_reason: "stop".into(), ..Default::default() })
        }
    }

    /// One request against a `Recorder` server: (status line, body, sampling seen).
    fn exchange(
        defaults: SamplingDefaults,
        method: &str,
        path: &str,
        body: &str,
    ) -> Reply {
        let seen = Seen::default();
        let backend = Recorder(seen.clone());
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let config = ServeConfig { sampling_defaults: defaults, ..Default::default() };
        let server = std::thread::spawn(move || {
            serve_connections(listener.incoming().take(1), backend, config).unwrap();
        });
        let mut client = TcpStream::connect(addr).unwrap();
        client.set_read_timeout(Some(Duration::from_secs(10))).unwrap();
        write!(client, "{method} {path} HTTP/1.1\r\nConnection: close\r\nContent-Length: {}\r\n\r\n{body}", body.len()).unwrap();
        let mut response = String::new();
        client.read_to_string(&mut response).unwrap();
        server.join().unwrap();
        let (head, body) = response.split_once("\r\n\r\n").unwrap();
        let seen = seen.lock().unwrap().clone();
        (head.lines().next().unwrap().to_owned(), body.to_owned(), seen)
    }

    fn post(defaults: SamplingDefaults, path: &str, body: Value) -> Reply {
        exchange(defaults, "POST", path, &body.to_string())
    }

    fn chat(extra: Value) -> Value {
        let mut body = json!({"messages":[{"role":"user","content":"hi"}],"max_tokens":4});
        body.as_object_mut().unwrap().extend(extra.as_object().unwrap().clone());
        body
    }

    fn completion(extra: Value) -> Value {
        let mut body = json!({"prompt":"hi","max_tokens":4});
        body.as_object_mut().unwrap().extend(extra.as_object().unwrap().clone());
        body
    }

    fn message(extra: Value) -> Value {
        let mut body = json!({"model":"fixture","max_tokens":4,"messages":[{"role":"user","content":"hi"}]});
        body.as_object_mut().unwrap().extend(extra.as_object().unwrap().clone());
        body
    }

    const CONFIGURED: SamplingDefaults = SamplingDefaults {
        temperature: Some(0.4),
        top_p: Some(0.85),
        top_k: Some(12),
        min_p: Some(0.1),
        presence_penalty: Some(0.3),
        repetition_penalty: Some(1.05),
    };

    #[test]
    fn unset_defaults_keep_builtin_sampling_and_models_body() {
        let none = SamplingDefaults::default();
        assert!(none.is_empty());
        for (path, body) in [("/v1/chat/completions", chat(json!({}))), ("/v1/completions", completion(json!({})))] {
            let (status, _, seen) = post(none, path, body);
            assert_eq!(status, "HTTP/1.1 200 OK", "{path}");
            assert_eq!(seen, [(0.0, 1.0, 0, 0.0, 0.0, 1.0)], "{path}");
        }
        let (status, _, seen) = post(none, "/v1/messages", message(json!({})));
        assert_eq!(status, "HTTP/1.1 200 OK");
        assert_eq!(seen, [(1.0, 1.0, 0, 0.0, 0.0, 1.0)]);
        let (status, body, _) = exchange(none, "GET", "/v1/models", "");
        assert_eq!(status, "HTTP/1.1 200 OK");
        assert_eq!(body, json!({"object":"list","data":[{"id":"fixture","object":"model","owned_by":"bare"}]}).to_string());
    }

    #[test]
    fn configured_defaults_fill_omitted_fields_and_are_advertised() {
        let expected = (0.4, 0.85, 12, 0.1, 0.3, 1.05);
        for (path, body) in [("/v1/chat/completions", chat(json!({}))), ("/v1/completions", completion(json!({})))] {
            let (status, _, seen) = post(CONFIGURED, path, body);
            assert_eq!(status, "HTTP/1.1 200 OK", "{path}");
            assert_eq!(seen, [expected], "{path}");
        }
        let (status, _, seen) = post(CONFIGURED, "/v1/messages", message(json!({})));
        assert_eq!(status, "HTTP/1.1 200 OK");
        assert_eq!(seen, [expected]);

        let (_, body, _) = exchange(CONFIGURED, "GET", "/v1/models", "");
        let models: Value = serde_json::from_str(&body).unwrap();
        let advertised = &models["default_sampling"];
        assert_eq!(advertised["top_k"], 12);
        assert_eq!(advertised.as_object().unwrap().len(), 6);
        assert!((advertised["min_p"].as_f64().unwrap() - 0.1).abs() < 1e-6);
        assert!((advertised["temperature"].as_f64().unwrap() - 0.4).abs() < 1e-6);

        let partial = SamplingDefaults { top_k: Some(8), repetition_penalty: Some(1.0), ..Default::default() };
        let (_, body, _) = exchange(partial, "GET", "/v1/models", "");
        let models: Value = serde_json::from_str(&body).unwrap();
        assert_eq!(models["default_sampling"], json!({"top_k":8,"repetition_penalty":1.0}));
        let (_, _, seen) = post(partial, "/v1/chat/completions", chat(json!({})));
        assert_eq!(seen, [(0.0, 1.0, 8, 0.0, 0.0, 1.0)]);
    }

    #[test]
    fn explicit_client_values_always_win() {
        let explicit = json!({"temperature":0.0,"top_p":1.0,"top_k":-1,"min_p":0.0,"presence_penalty":0.0,"repetition_penalty":1.0});
        for (path, body) in [
            ("/v1/chat/completions", chat(explicit.clone())),
            ("/v1/completions", completion(explicit.clone())),
        ] {
            let (status, _, seen) = post(CONFIGURED, path, body);
            assert_eq!(status, "HTTP/1.1 200 OK", "{path}");
            assert_eq!(seen, [(0.0, 1.0, 0, 0.0, 0.0, 1.0)], "{path}");
        }
        let (_, _, seen) = post(CONFIGURED, "/v1/chat/completions", chat(json!({"top_k":0})));
        assert_eq!(seen, [(0.4, 0.85, 0, 0.1, 0.3, 1.05)]);
        let (_, _, seen) = post(CONFIGURED, "/v1/completions", completion(json!({"top_k":3,"temperature":1.5})));
        assert_eq!(seen, [(1.5, 0.85, 3, 0.1, 0.3, 1.05)]);
        // Invalid explicit values are still rejected even with defaults configured.
        let (status, _, seen) = post(CONFIGURED, "/v1/chat/completions", chat(json!({"top_k":-2})));
        assert_eq!(status, "HTTP/1.1 400 Bad Request");
        assert!(seen.is_empty());

        let (_, _, seen) = post(CONFIGURED, "/v1/messages", message(json!({"temperature":0.0,"top_p":1.0})));
        assert_eq!(seen, [(0.0, 1.0, 12, 0.1, 0.3, 1.05)]);
    }

    #[test]
    fn n_above_one_uses_the_resolved_temperature() {
        let warm = SamplingDefaults { temperature: Some(0.7), ..Default::default() };
        for (path, body) in [
            ("/v1/chat/completions", chat(json!({"n":2}))),
            ("/v1/completions", completion(json!({"n":2}))),
        ] {
            let (status, resp, seen) = post(warm, path, body.clone());
            assert_eq!(status, "HTTP/1.1 200 OK", "{path}: {resp}");
            assert_eq!(serde_json::from_str::<Value>(&resp).unwrap()["choices"].as_array().unwrap().len(), 2);
            assert!(seen.iter().all(|s| s.0 == 0.7), "{seen:?}");
            // Greedy by default (or explicitly) still rejects n > 1.
            let (status, _, _) = post(SamplingDefaults::default(), path, body.clone());
            assert_eq!(status, "HTTP/1.1 400 Bad Request", "{path}");
            let mut greedy = body;
            greedy["temperature"] = json!(0.0);
            let (status, _, _) = post(warm, path, greedy);
            assert_eq!(status, "HTTP/1.1 400 Bad Request", "{path}");
        }
    }

    #[test]
    fn anthropic_clamps_server_temperature_but_rejects_client_temperature() {
        let hot = SamplingDefaults { temperature: Some(1.5), ..Default::default() };
        let (status, _, seen) = post(hot, "/v1/messages", message(json!({})));
        assert_eq!(status, "HTTP/1.1 200 OK");
        assert_eq!(seen, [(1.0, 1.0, 0, 0.0, 0.0, 1.0)]);
        let (status, body, seen) = post(hot, "/v1/messages", message(json!({"temperature":1.5})));
        assert_eq!(status, "HTTP/1.1 400 Bad Request");
        assert!(body.contains("temperature and top_p must be between 0 and 1"), "{body}");
        assert!(seen.is_empty());
        // OpenAI routes accept the same default unclamped.
        let (_, _, seen) = post(hot, "/v1/chat/completions", chat(json!({})));
        assert_eq!(seen, [(1.5, 1.0, 0, 0.0, 0.0, 1.0)]);
    }

    #[test]
    fn anthropic_extra_sampling_fields_suppress_server_defaults() {
        let params = anthropic::parse_with_effort(
            message(json!({"top_k":5,"presence_penalty":0.0})).to_string().as_bytes(),
            false,
            false,
            0.0,
            &CONFIGURED,
        )
        .unwrap()
        .params;
        assert_eq!((params.top_k, params.presence_penalty, params.repetition_penalty), (0, 0.0, 1.05));
        assert_eq!(params.unsupported_options, ["presence_penalty", "top_k"]);
    }

    #[test]
    fn validate_rejects_out_of_range_and_non_finite_defaults() {
        assert!(SamplingDefaults::default().validate().is_ok());
        assert!(CONFIGURED.validate().is_ok());
        let edges = SamplingDefaults {
            temperature: Some(2.0),
            top_p: Some(0.0),
            top_k: Some(0),
            min_p: Some(1.0),
            presence_penalty: Some(-2.0),
            repetition_penalty: Some(4.0),
        };
        assert!(edges.validate().is_ok());
        for bad in [
            SamplingDefaults { temperature: Some(-0.1), ..Default::default() },
            SamplingDefaults { temperature: Some(2.01), ..Default::default() },
            SamplingDefaults { temperature: Some(f32::NAN), ..Default::default() },
            SamplingDefaults { temperature: Some(f32::INFINITY), ..Default::default() },
            SamplingDefaults { top_p: Some(1.1), ..Default::default() },
            SamplingDefaults { top_p: Some(f32::NAN), ..Default::default() },
            SamplingDefaults { presence_penalty: Some(2.5), ..Default::default() },
            SamplingDefaults { presence_penalty: Some(f32::NEG_INFINITY), ..Default::default() },
            SamplingDefaults { repetition_penalty: Some(0.0), ..Default::default() },
            SamplingDefaults { repetition_penalty: Some(4.5), ..Default::default() },
            SamplingDefaults { repetition_penalty: Some(f32::INFINITY), ..Default::default() },
        ] {
            let err = bad.validate().unwrap_err();
            assert!(err.starts_with("default "), "{err}");
        }
        let err = SamplingDefaults { top_p: Some(1.5), ..Default::default() }.validate().unwrap_err();
        assert!(err.contains("top_p") && err.contains("0.0..=1.0"), "{err}");
        // Invalid defaults fail before serving any connection.
        let config = ServeConfig {
            sampling_defaults: SamplingDefaults { temperature: Some(3.0), ..Default::default() },
            ..Default::default()
        };
        let err = serve_connections(std::iter::empty(), Recorder(Seen::default()), config).unwrap_err();
        assert!(err.contains("temperature"), "{err}");
    }

    #[test]
    fn min_p_validation_override_and_nemochonk_effort_mapping() {
        for bad in [
            SamplingDefaults { min_p: Some(-0.01), ..Default::default() },
            SamplingDefaults { min_p: Some(1.01), ..Default::default() },
            SamplingDefaults { min_p: Some(f32::NAN), ..Default::default() },
            SamplingDefaults { min_p: Some(f32::INFINITY), ..Default::default() },
        ] {
            let err = bad.validate().unwrap_err();
            assert!(err.contains("min_p"), "{err}");
        }
        let (status, _, seen) = post(CONFIGURED, "/v1/chat/completions", chat(json!({"min_p": 0.0})));
        assert_eq!(status, "HTTP/1.1 200 OK");
        assert_eq!(seen, [(0.4, 0.85, 12, 0.0, 0.3, 1.05)]);
        let (status, _, seen) = post(CONFIGURED, "/v1/messages", message(json!({"min_p": 0.0})));
        assert_eq!(status, "HTTP/1.1 200 OK");
        assert_eq!(seen, [(0.4, 0.85, 12, 0.0, 0.3, 1.05)]);
        let (status, _, seen) = post(CONFIGURED, "/v1/chat/completions", chat(json!({"min_p": 1.5})));
        assert_eq!(status, "HTTP/1.1 400 Bad Request");
        assert!(seen.is_empty());

        let mut p = GenerateParams { reasoning_effort: 0.0, ..Default::default() };
        assert_eq!(p.nemochonk_reasoning_effort(), "none");
        p.reasoning_effort = 0.2;
        assert_eq!(p.nemochonk_reasoning_effort(), "low");
        p.reasoning_effort = 0.7;
        assert_eq!(p.nemochonk_reasoning_effort(), "high");
        p.reasoning_effort = 1.0;
        assert_eq!(p.nemochonk_reasoning_effort(), "max");
        for (level, mapped) in [
            ("none", "none"), ("off", "none"), ("minimal", "low"), ("low", "low"), ("medium", "high"),
            ("high", "high"), ("xhigh", "max"), ("max", "max"),
        ] {
            p.reasoning_effort = parse_effort(Some(&json!(level))).unwrap();
            assert_eq!(p.nemochonk_reasoning_effort(), mapped, "{level}");
        }
    }

    #[test]
    fn efforts_can_be_numeric_strings() {
        let parse = |effort: Value| parse_effort(Some(&effort));
        for number in [0.0, 0.35, 0.7, 0.99, 1e-300] {
            assert_eq!(parse(json!(number.to_string())), parse(json!(number)), "{number}");
        }
        assert_eq!(parse(json!(" 0.5 ")), Ok(0.5));
        assert!(parse(json!("1e-300")).unwrap() > 0.0);
        for bad in ["1", "0.990000001", "-0.1", "nan", "inf"] {
            assert!(parse(json!(bad)).unwrap_err().contains("must be in [0.0, 0.99]"), "{bad}");
        }
        for bad in ["", "hgih", "0.5x"] {
            assert!(parse(json!(bad)).unwrap_err().contains("unknown reasoning_effort"), "{bad}");
        }
    }
}
