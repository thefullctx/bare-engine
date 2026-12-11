use std::cell::RefCell;
use std::collections::HashMap;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{IpAddr, TcpListener, TcpStream};
use std::num::NonZeroUsize;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{mpsc, Arc, Mutex};
use std::time::{Duration, Instant};

use serde::Deserialize;
use serde_json::{json, Value};

mod anthropic;
pub mod metrics;
mod refusal_guard;
// Share the runtime affinity implementation without changing workspace dependencies.
#[path = "../../bare-runtime/src/affinity.rs"]
mod affinity;
pub mod scheduler;

use scheduler::{ResponseEvents, ServerChunk};

pub use metrics::{MetricsBackend, ServerMetrics};
pub use scheduler::{BatchInferenceBackend, BatchRequest};

pub fn server_banner() -> &'static str {
    "bare-server v0.4 (OpenAI + Anthropic HTTP/SSE)"
}

/// Default cap on an HTTP request body: large enough for base64 multimodal requests.
pub const DEFAULT_MAX_BODY_BYTES: usize = 64 * 1024 * 1024;
pub const DEFAULT_MAX_CONNECTIONS: usize = 256;
pub const DEFAULT_MAX_CONNECTIONS_PER_IP: usize = 32;
const MAX_REJECTION_DRAINS: usize = 64;
/// Longest accepted request line (method, target, version).
pub const MAX_REQUEST_LINE_BYTES: usize = 8 * 1024;
/// Most header lines accepted in one request.
pub const MAX_HEADER_COUNT: usize = 64;
/// Most header bytes (all header lines together) accepted in one request.
pub const MAX_HEADER_BYTES: usize = 64 * 1024;

#[derive(Debug, Clone)]
pub struct ServeConfig {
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
    /// Requests whose `Content-Length` exceeds this are answered `413` unread.
    pub max_body_bytes: usize,
    /// `Access-Control-Allow-Origin` value; `None` sends no CORS headers and answers
    /// `OPTIONS` with `405`.
    pub cors_origin: Option<String>,
}

impl Default for ServeConfig {
    fn default() -> Self {
        Self {
            api_key: None,
            max_queue: 32,
            max_connections: DEFAULT_MAX_CONNECTIONS,
            max_connections_per_ip: DEFAULT_MAX_CONNECTIONS_PER_IP,
            first_byte_timeout: Duration::from_secs(5),
            body_grace: Duration::from_secs(10),
            body_min_bytes_per_sec: NonZeroUsize::new(256 * 1024).unwrap(),
            header_timeout: Duration::from_secs(30),
            max_body_bytes: DEFAULT_MAX_BODY_BYTES,
            cors_origin: None,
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

#[derive(Debug, Clone, Default)]
pub struct GenerateParams {
    pub requested_model: Option<String>,
    pub prompt: String,
    pub messages: Vec<Value>,
    pub tools: Option<Vec<Value>>,
    pub tool_choice: Option<Value>,
    pub is_chat: bool,
    pub max_tokens: usize,
    pub temperature: f32,
    pub top_p: f32,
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

#[derive(Debug, Clone)]
pub enum StreamEvent {
    /// Prompt accounting, sent before generated content when known.
    Start { prompt_tokens: usize, cached_tokens: usize },
    Reasoning(String),
    Content(String),
    ToolCall {
        index: usize,
        id: String,
        name: String,
        arguments: String,
    },
}

#[derive(Debug, Clone, Default)]
pub struct GenerateStats {
    pub prompt_tokens: usize,
    pub cached_tokens: usize,
    pub ssd_spilled: bool,
    pub ssd_restored: bool,
    pub completion_tokens: usize,
    pub finish_reason: String,
    /// Request start to first streamed token (ms), when the backend measures it.
    pub ttft_ms: Option<f64>,
    pub decode_tok_s: Option<f64>,
    /// DSpark draft acceptance (%), speculative backends only.
    pub accept_rate_pct: Option<f64>,
    /// Mean speculative draft length K, speculative backends only.
    pub mean_k: Option<f64>,
    /// Whether a cached KV prefix was reused, when the backend has a prefix cache.
    pub prefix_cache_hit: Option<bool>,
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
    {
        return Err(rejection.to_owned());
    }
    Ok(())
}

pub(crate) fn add_generation_metrics(usage: &mut Value, stats: &GenerateStats) {
    for (name, value) in [
        ("ttft_ms", stats.ttft_ms),
        ("decode_tok_s", stats.decode_tok_s),
        ("accept_rate_pct", stats.accept_rate_pct),
        ("mean_k", stats.mean_k),
    ] {
        if let Some(value) = value.filter(|value| value.is_finite()) {
            usage[name] = json!(value);
        }
    }
}

pub trait InferenceBackend {
    fn model_id(&self) -> &str;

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
}

#[derive(Debug, Deserialize)]
struct CompletionReq {
    #[serde(default)]
    model: Option<String>,
    prompt: String,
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
    chat_template_kwargs: Option<ChatTemplateKwargs>,
    max_completion_tokens: Option<Value>,
    max_tokens: Option<Value>,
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

fn parse_token_limit(value: Option<&Value>, field: &str) -> Result<usize, String> {
    let Some(value) = value else {
        return Ok(default_max_tokens());
    };
    value
        .as_u64()
        .and_then(|limit| usize::try_from(limit).ok())
        .filter(|&limit| limit > 0)
        .ok_or_else(|| format!("{field} must be a positive integer"))
}

fn parse_completion_request(body: &[u8]) -> Result<(CompletionReq, usize), String> {
    let parsed: CompletionReq = serde_json::from_slice(body).map_err(|e| e.to_string())?;
    let max_tokens = parse_token_limit(parsed.max_tokens.as_ref(), "max_tokens")?;
    Ok((parsed, max_tokens))
}

fn parse_chat_request<B: BatchInferenceBackend>(body: &[u8]) -> Result<(GenerateParams, bool), String> {
    let mut parsed: ChatCompletionReq = serde_json::from_slice(body).map_err(|e| e.to_string())?;
    let max_completion_tokens = parsed
        .max_completion_tokens
        .as_ref()
        .map(|value| parse_token_limit(Some(value), "max_completion_tokens"))
        .transpose()?;
    let legacy_max_tokens = parse_token_limit(parsed.max_tokens.as_ref(), "max_tokens")?;
    let max_tokens = max_completion_tokens.unwrap_or(legacy_max_tokens);
    validate_choices(parsed.n, parsed.stream, parsed.temperature.unwrap_or(0.0))?;
    let thinking = parsed.chat_template_kwargs.unwrap_or_default();
    let reasoning_effort = thinking.resolve(
        parsed.enable_thinking,
        parsed.reasoning_effort.as_ref(),
        None,
        0.9,
    )?;
    thinking.apply_to_history(&mut parsed.messages);
    let stop = parse_stop_sequences(parsed.stop.as_ref());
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
    let (_, prompt, image_urls) = extract_chat_multimodal(&parsed.messages).unwrap_or_default();
    Ok((
        GenerateParams {
            requested_model: parsed.model,
            prompt,
            messages: parsed.messages,
            tools: parsed.tools,
            tool_choice: parsed.tool_choice,
            is_chat: true,
            max_tokens,
            temperature: parsed.temperature.unwrap_or(0.0),
            top_p: parsed.top_p.unwrap_or(1.0),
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
        parsed.stream,
    ))
}

fn default_max_tokens() -> usize {
    512
}

fn parse_stop_sequences(val: Option<&Value>) -> Vec<String> {
    match val {
        Some(Value::String(s)) if !s.is_empty() => vec![s.clone()],
        Some(Value::Array(arr)) => arr
            .iter()
            .filter_map(|v| v.as_str().map(str::to_string))
            .filter(|s| !s.is_empty())
            .collect(),
        _ => Vec::new(),
    }
}

#[derive(Debug, Default, Deserialize)]
struct ChatTemplateKwargs {
    enable_thinking: Option<bool>,
    preserve_thinking: Option<bool>,
}

impl ChatTemplateKwargs {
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
                return Err("conflict thinking settings: enable_thinking values disagree".into());
            }
            enabled = Some(flag);
        }
        let explicit = reasoning_effort
            .filter(|value| !value.is_null())
            .map(|value| parse_effort(Some(value)))
            .transpose()?;
        if let (Some(enabled), Some(effort)) = (enabled, explicit) {
            if enabled != (effort > 0.0) {
                return Err("conflict thinking settings: enable_thinking disagrees with reasoning_effort".into());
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
            other => Err(format!("unknown reasoning_effort: {other}")),
        };
    }
    if let Some(num) = v.as_f64() {
        if !(0.0..=0.99).contains(&num) {
            return Err(format!("reasoning_effort must be in [0.0, 0.99], got {num}"));
        }
        let effort = num as f32;
        // Keep a positive request enabled even if the legacy f32 would underflow.
        return Ok(if num > 0.0 && effort == 0.0 {
            f32::from_bits(1)
        } else {
            effort
        });
    }
    Err(format!("invalid reasoning_effort: {v}"))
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
    headers: HashMap<String, String>,
    content_len: usize,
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
const HEADERS_TOO_LARGE: &str = "431 Request Header Fields Too Large";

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
fn read_bounded_line<R: BufRead>(reader: &mut R, limit: usize) -> Result<Line, HttpError> {
    let mut buf = Vec::new();
    reader
        .by_ref()
        .take(limit as u64 + 1)
        .read_until(b'\n', &mut buf)
        .map_err(|error| request_read_error(error, "request headers"))?;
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
    let req_line = match read_bounded_line(reader, MAX_REQUEST_LINE_BYTES)? {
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

    let mut headers = HashMap::new();
    let mut content_len: Option<usize> = None;
    let (mut header_bytes, mut header_count) = (0usize, 0usize);
    loop {
        let remaining = MAX_HEADER_BYTES - header_bytes;
        let line = match read_bounded_line(reader, remaining)? {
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
            "transfer-encoding" => {
                return Err(HttpError::new(
                    "501 Not Implemented",
                    "Transfer-Encoding is not supported; send Content-Length",
                ))
            }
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

    Ok(RequestHead {
        method,
        path,
        headers,
        content_len: content_len.unwrap_or(0),
    })
}

fn read_request_body(
    reader: &mut impl Read,
    content_len: usize,
    max_body_bytes: usize,
) -> Result<Vec<u8>, HttpError> {
    if content_len > max_body_bytes {
        return Err(HttpError::new(
            "413 Payload Too Large",
            format!("request body of {content_len} bytes exceeds the {max_body_bytes}-byte limit"),
        ));
    }
    let mut body = vec![0u8; content_len];
    reader
        .read_exact(&mut body)
        .map_err(|error| request_read_error(error, "request body"))?;
    Ok(body)
}

thread_local! {
    /// CORS header block for responses written on this thread. Every connection is
    /// handled on its own thread, which sets this from `ServeConfig::cors_origin`
    /// before writing anything; it is empty (no CORS headers) otherwise.
    static CORS_HEADERS: RefCell<String> = const { RefCell::new(String::new()) };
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

/// The CORS headers configured for the current connection (possibly empty).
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
    let resp = format!(
        "HTTP/1.1 {status}\r\n{}Content-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        cors_headers(),
        body.len()
    );
    let _ = stream.write_all(resp.as_bytes());
    let _ = stream.flush();
}

fn write_text_response(stream: &mut TcpStream, status: &str, content_type: &str, body: &str) {
    let resp = format!(
        "HTTP/1.1 {status}\r\n{}Content-Type: {content_type}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        cors_headers(),
        body.len()
    );
    let _ = stream.write_all(resp.as_bytes());
    let _ = stream.flush();
}

fn write_cors_preflight(stream: &mut TcpStream) {
    let resp = format!(
        "HTTP/1.1 204 No Content\r\n{}Content-Length: 0\r\nConnection: close\r\n\r\n",
        cors_headers()
    );
    let _ = stream.write_all(resp.as_bytes());
    let _ = stream.flush();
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
    Anthropic,
    CountTokens,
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
    backend: B,
    config: ServeConfig,
) -> Result<(), String> {
    if let Some(origin) = config.cors_origin.as_deref() {
        validate_cors_origin(origin)?;
    }
    let now = Instant::now();
    for (name, timeout) in [
        ("header timeout", config.header_timeout),
        ("first-byte timeout", config.first_byte_timeout),
        ("body timeout", config.body_timeout(config.max_body_bytes)),
    ] {
        if now.checked_add(timeout).is_none() {
            return Err(format!("{name} is too large"));
        }
    }
    let catalog = ModelCatalog::new(backend.model_id(), backend.listed_models());
    let multimodal_rejection = backend.multimodal_rejection();
    let ordered_chat = backend.uses_ordered_chat();
    let (tx, rx) = mpsc::sync_channel(config.max_queue.max(1));
    let metrics = Arc::new(ServerMetrics::new());
    let worker_metrics = metrics.clone();
    std::thread::spawn(move || scheduler::run(backend, rx, &worker_metrics));

    let config = Arc::new(config);
    let active = Arc::new(AtomicUsize::new(0));
    let peers = Arc::new(Mutex::new(HashMap::new()));
    let drains = Arc::new(AtomicUsize::new(0));
    let cors = cors_header_block(config.cors_origin.as_deref());
    for stream in connections.into_iter().flatten() {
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
        let (catalog, config, tx, metrics) = (
            catalog.clone(),
            config.clone(),
            tx.clone(),
            metrics.clone(),
        );
        let _ = std::thread::Builder::new().spawn(move || {
            let _slot = slot;
            let _peer_slot = peer_slot;
            handle_connection::<B>(
                stream,
                &tx,
                &metrics,
                &config,
                &catalog,
                multimodal_rejection,
                ordered_chat,
            )
        });
    }
    Ok(())
}

enum PostRoute {
    Completions,
    Chat,
    Messages { count_only: bool },
}

fn handle_connection<B: BatchInferenceBackend>(
    mut stream: TcpStream,
    tx: &mpsc::SyncSender<BatchRequest>,
    metrics: &Arc<ServerMetrics>,
    config: &ServeConfig,
    catalog: &ModelCatalog,
    multimodal_rejection: Option<&str>,
    ordered_chat: bool,
) {
    let _ = stream.set_write_timeout(Some(Duration::from_secs(10)));
    CORS_HEADERS.with(|h| *h.borrow_mut() = cors_header_block(config.cors_origin.as_deref()));
    let started = Instant::now();
    let deadline = started + config.header_timeout;
    let first_byte_deadline = started + config.first_byte_timeout.min(config.header_timeout);
    let mut reader = BufReader::new(DeadlineReader {
        stream: &stream,
        deadline: first_byte_deadline,
        idle_timeout: Duration::MAX,
    });
    let head = match reader
        .fill_buf()
        .map(|_| ())
        .map_err(|error| request_read_error(error, "first request byte"))
        .and_then(|_| {
            reader.get_mut().deadline = deadline;
            read_request_head(&mut reader)
        })
    {
        Ok(head) if Instant::now() < deadline => head,
        result => {
            let error = result.err().unwrap_or_else(|| {
                HttpError::new(REQUEST_TIMEOUT, "request headers timed out")
            });
            write_openai_error(&mut stream, error.status, "invalid_request_error", &error.message);
            linger_close(&stream);
            return;
        }
    };

    let needs_auth = head.method != "OPTIONS"
        && (head.path.starts_with("/v1/") || head.path == "/metrics");
    if needs_auth && !is_authorized(&head.headers, config.api_key.as_deref()) {
        let message = "invalid or missing API key";
        let body = if matches!(head.path.as_str(), "/v1/messages" | "/v1/messages/count_tokens") {
            anthropic::error("authentication_error", message)
        } else {
            json!({"error":{"message":message,"type":"authentication_error"}})
        };
        write_json_response(&mut stream, "401 Unauthorized", &body.to_string());
        linger_close(&stream);
        return;
    }

    let route = match (head.method.as_str(), head.path.as_str()) {
        ("POST", "/v1/completions") => PostRoute::Completions,
        ("POST", "/v1/chat/completions") => PostRoute::Chat,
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
                ("GET", "/v1/models") => write_json_response(
                    &mut stream, "200 OK", &catalog.models_json().to_string(),
                ),
                _ => write_json_response(&mut stream, "404 Not Found", r#"{"error":"not found"}"#),
            }
            linger_close(&stream);
            return;
        }
    };

    // Keep any body bytes already buffered with the headers.
    let body_deadline = Instant::now() + config.body_timeout(head.content_len.min(config.max_body_bytes));
    let socket_reader = reader.get_mut();
    socket_reader.deadline = body_deadline;
    socket_reader.idle_timeout = Duration::from_secs(30);
    let body = match read_request_body(&mut reader, head.content_len, config.max_body_bytes) {
        Ok(body) if body.is_empty() || Instant::now() < body_deadline => body,
        result => {
            let error = result.err().unwrap_or_else(|| {
                HttpError::new(REQUEST_TIMEOUT, "request body timed out")
            });
            write_openai_error(&mut stream, error.status, "invalid_request_error", &error.message);
            linger_close(&stream);
            return;
        }
    };

    match route {
        PostRoute::Completions => {
            let (parsed, max_tokens) = match parse_completion_request(&body) {
                Ok(v) => v,
                Err(e) => {
                    write_openai_error(&mut stream, "400 Bad Request", "invalid_request_error", &e);
                    return;
                }
            };
            if let Err(e) = validate_choices(parsed.n, parsed.stream, parsed.temperature.unwrap_or(0.0)) {
                write_openai_error(&mut stream, "400 Bad Request", "invalid_request_error", &e);
                return;
            }
            let params = GenerateParams {
                requested_model: parsed.model,
                prompt: parsed.prompt,
                messages: Vec::new(),
                tools: None,
                tool_choice: None,
                is_chat: false,
                max_tokens,
                temperature: parsed.temperature.unwrap_or(0.0),
                top_p: parsed.top_p.unwrap_or(1.0),
                seed: parsed.seed,
                stop: parse_stop_sequences(parsed.stop.as_ref()),
                reasoning_effort: 0.0,
                image_urls: Vec::new(),
                response_format: ResponseFormat::Text,
                refusal_guard: true,
                choice_index: 0,
                choice_count: parsed.n,
                retain_prompt: true,
            };
            let Some(model_id) = preflight_model(&mut stream, catalog, &params, Protocol::OpenAi) else { return };
            deliver(
                &mut stream,
                tx,
                metrics,
                &model_id,
                params,
                None,
                Protocol::OpenAi,
                parsed.stream,
            );
        }
        PostRoute::Chat => {
            let parsed = reject_visual_request(&body, multimodal_rejection)
                .and_then(|()| parse_chat_request::<B>(&body))
                .and_then(|(params, streaming)| {
                    let wire = ordered_chat
                        .then(|| WireChat::openai(&body, &params))
                        .transpose()?;
                    Ok((params, streaming, wire))
                });
            let (params, streaming, wire) = match parsed {
                Ok(v) => v,
                Err(e) => {
                    write_json_response(
                        &mut stream,
                        "400 Bad Request",
                        &json!({"error": {"message": e, "type": "invalid_request_error"}}).to_string(),
                    );
                    return;
                }
            };
            let Some(model_id) = preflight_model(&mut stream, catalog, &params, Protocol::OpenAi) else { return };
            deliver(
                &mut stream,
                tx,
                metrics,
                &model_id,
                params,
                wire,
                Protocol::OpenAi,
                streaming,
            );
        }
        PostRoute::Messages { count_only } => {
            let parsed = match reject_visual_request(&body, multimodal_rejection)
                .and_then(|()| anthropic::parse(&body, count_only))
                .and_then(|parsed| {
                    B::validate_response_format(&parsed.params.response_format)?;
                    let wire = ordered_chat
                        .then(|| anthropic::wire_chat(&body, &parsed.params))
                        .transpose()?;
                    Ok((parsed, wire))
                }) {
                Ok(parsed) => parsed,
                Err(error) => {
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
            let Some(model_id) = preflight_model(&mut stream, catalog, &parsed.params, protocol) else { return };
            deliver(
                &mut stream,
                tx,
                metrics,
                &model_id,
                parsed.params,
                wire,
                protocol,
                parsed.stream,
            );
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
    if protocol == Protocol::OpenAi {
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
            write_model_not_found(stream, protocol, &e);
            None
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn deliver(
    stream: &mut TcpStream,
    tx: &mpsc::SyncSender<BatchRequest>,
    metrics: &Arc<ServerMetrics>,
    model_id: &str,
    mut params: GenerateParams,
    mut wire: Option<WireChat>,
    protocol: Protocol,
    streaming: bool,
) {
    let count_only = protocol == Protocol::CountTokens;
    let mut guard_reply = None;
    if !count_only && params.refusal_guard {
        match refusal_guard::evaluate(&params.messages) {
            refusal_guard::Action::Continue => {}
            refusal_guard::Action::Nudge(reminder) => {
                metrics.record_refusal_guard(false);
                let message = json!({"role":"system","content":reminder});
                if let Some(wire) = &mut wire {
                    wire.append_message(&message);
                }
                params.messages.push(message);
            }
            refusal_guard::Action::Stop(text) => {
                metrics.record_refusal_guard(true);
                guard_reply = Some(text);
            }
        }
    }
    let choices = params.choice_count;
    let (mut job, connection) = BatchRequest::channel(params, choices, count_only, metrics.clone());
    job.wire = wire;
    let is_chat = job.params.is_chat;
    let thinking = job.params.reasoning_effort > 0.0;
    if let Some(text) = guard_reply {
        for index in 0..choices {
            job.event(index, StreamEvent::Start { prompt_tokens: 0, cached_tokens: 0 });
            job.event(index, StreamEvent::Content(text.clone()));
            job.finish(index, Ok(GenerateStats { finish_reason: "stop".into(), ..Default::default() }));
        }
    } else if let Err(e) = tx.try_send(job) {
        let (status, openai_kind, anthropic_kind, message) = match e {
            mpsc::TrySendError::Full(_) => ("429 Too Many Requests", "rate_limit_error", "rate_limit_error", "request queue full"),
            mpsc::TrySendError::Disconnected(_) => ("503 Service Unavailable", "server_error", "api_error", "inference worker unavailable"),
        };
        if protocol == Protocol::OpenAi {
            write_openai_error(stream, status, openai_kind, message);
        } else {
            write_json_response(stream, status, &anthropic::error(anthropic_kind, message).to_string());
        }
        return;
    }
    let rx = &connection.receiver;
    // Each connection echoes its own job's resolved model (never another batch member's):
    // the scheduler records it when it admits the job, before the job's first event.
    let model = connection.echo(model_id);
    match protocol {
        Protocol::Anthropic if !streaming => {
            // Nothing is written before the reply is complete, so wait for the first chunk:
            // by then the worker has resolved this job's model.
            let first = scheduler::receive(stream, rx);
            anthropic::generate(stream, model.get(), thinking, false, ResponseEvents::with_first(rx, first))
        }
        // SSE headers go out immediately; `message_start` carries this request's model as
        // resolved so far (the worker's value once admitted, else the identical pre-flight).
        Protocol::Anthropic => anthropic::generate(stream, model.get(), thinking, true, ResponseEvents::new(rx)),
        Protocol::OpenAi => handle_generation(stream, model, is_chat, streaming, choices, rx),
        Protocol::CountTokens => {
            let Some(ServerChunk::Count(res)) = scheduler::receive(stream, rx) else { return };
            let (status, body) = match res {
                Ok(input_tokens) => ("200 OK", json!({"input_tokens":input_tokens})),
                Err(e) if is_model_not_found(&e) => {
                    ("404 Not Found", anthropic::error("not_found_error", model_not_found_message(&e)))
                }
                Err(e) => ("400 Bad Request", anthropic::error("invalid_request_error", &e)),
            };
            write_json_response(stream, status, &body.to_string());
        }
    }
}

fn handle_generation(
    stream: &mut TcpStream,
    model: scheduler::ModelEcho<'_>,
    is_chat: bool,
    streaming: bool,
    choices: usize,
    rx: &mpsc::Receiver<ServerChunk>,
) {
    static NEXT_REQUEST: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
    let ordinal = NEXT_REQUEST.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let id = format!("{}-{ordinal}", if is_chat { "bare-chat" } else { "bare-cmpl" });
    if streaming {
        let hdr = format!(
            "HTTP/1.1 200 OK\r\n{}Content-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n",
            cors_headers()
        );
        if stream.write_all(hdr.as_bytes()).is_err() || stream.flush().is_err() {
            return;
        }
        let mut aborted = false;
        let mut has_tools = false;
        let res = ResponseEvents::new(rx).choice(stream, |stream, ev| {
            let payload = if is_chat {
                let delta = match ev {
                    StreamEvent::Start { .. } => return true,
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
                json!({
                    "id": id,
                    "object": "chat.completion.chunk",
                    "model": model.get(),
                    "choices": [{"index": 0, "delta": delta, "finish_reason": null}]
                })
                .to_string()
            } else {
                let txt = match ev {
                    StreamEvent::Content(c) | StreamEvent::Reasoning(c) => c,
                    StreamEvent::ToolCall { .. } | StreamEvent::Start { .. } => String::new(),
                };
                if txt.is_empty() {
                    return true;
                }
                json!({
                    "id": id,
                    "object": "text_completion",
                    "model": model.get(),
                    "choices": [{"index": 0, "text": txt, "finish_reason": null}]
                })
                .to_string()
            };
            let sse = format_sse_data(&payload);
            if stream.write_all(sse.as_bytes()).is_err() || stream.flush().is_err() {
                aborted = true;
                return false;
            }
            true
        });

        if !aborted {
            let stats = match res {
                Ok(stats) => stats,
                Err(e) => {
                    let payload = if is_model_not_found(&e) {
                        json!({"error": {"message": model_not_found_message(&e), "type": "model_not_found", "code": "model_not_found"}})
                    } else {
                        json!({"error": {"message": e, "type": "server_error"}})
                    }
                    .to_string();
                    let _ = stream.write_all(format_sse_data(&payload).as_bytes());
                    let _ = stream.write_all(format_sse_data("[DONE]").as_bytes());
                    let _ = stream.flush();
                    return;
                }
            };
            if is_chat {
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
                add_generation_metrics(&mut usage, &stats);
                let end_payload = json!({
                    "id": id,
                    "object": "chat.completion.chunk",
                    "model": model.get(),
                    "choices": [{"index": 0, "delta": {}, "finish_reason": finish}],
                    "usage": usage
                })
                .to_string();
                let _ = stream.write_all(format_sse_data(&end_payload).as_bytes());
            }
            let done = format_sse_data("[DONE]");
            let _ = stream.write_all(done.as_bytes());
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
        let mut single_stats: Option<GenerateStats> = None;
        while finished < choices {
            match scheduler::receive(stream, rx) {
                Some(ServerChunk::Event(index, event)) if index < choices => {
                    let choice = &mut output[index];
                    match event {
                        StreamEvent::Start { .. } => {}
                        StreamEvent::Reasoning(r) => choice.reasoning.push_str(&r),
                        StreamEvent::Content(c) => choice.text.push_str(&c),
                        StreamEvent::ToolCall { id, name, arguments, .. } => {
                            choice.calls.push(json!({"id":id,"type":"function",
                                "function":{"name":name,"arguments":arguments}}));
                        }
                    }
                }
                Some(ServerChunk::Finished(index, Ok(stats))) if index < choices && output[index].finish.is_empty() => {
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
                    if choices == 1 {
                        single_stats = Some(stats);
                    }
                    finished += 1;
                }
                Some(ServerChunk::Finished(_, Err(e))) => {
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
        if let Some(s) = single_stats.as_ref() {
            add_generation_metrics(&mut usage, s);
        }
        let body = json!({"id":id,"object":if is_chat { "chat.completion" } else { "text_completion" },
            "model":model.get(),"choices":output,"usage":usage});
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
            (json!({"max_completion_tokens": null, "max_tokens": null}), 512),
            (json!({"max_tokens": null}), 512),
            (json!({}), 512),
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
            assert_eq!(parsed_stream, stream);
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
                "POST {path} HTTP/1.1\r\nContent-Length: {}\r\n\r\n{body}",
                body.len()
            )
            .unwrap();

            let (tx, rx) = mpsc::sync_channel(1);
            let handler = std::thread::spawn(move || {
                handle_connection::<StructuredFixture>(
                    socket,
                    &tx,
                    &Arc::new(ServerMetrics::new()),
                    &ServeConfig::default(),
                    &ModelCatalog::new("fixture", Vec::new()),
                    None,
                    false,
                );
            });
            let job = rx.recv_timeout(std::time::Duration::from_secs(5)).unwrap();
            let retain_prompt = job.params.retain_prompt;
            drop(job);
            handler.join().unwrap();
            assert!(retain_prompt, "{path} should retain the prompt");
        }
    }

    fn fixture_http_response(body: Value, fail: bool) -> String {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let mut client = TcpStream::connect(listener.local_addr().unwrap()).unwrap();
        client
            .set_read_timeout(Some(std::time::Duration::from_secs(5)))
            .unwrap();
        let (socket, _) = listener.accept().unwrap();
        let body = body.to_string();
        write!(client, "POST /v1/chat/completions HTTP/1.1\r\nContent-Length: {}\r\n\r\n{body}", body.len()).unwrap();
        serve_connections([Ok(socket)], StructuredFixture { fail }, ServeConfig::default()).unwrap();
        let mut response = String::new();
        client.read_to_string(&mut response).unwrap();
        response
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

    fn parse_raw(raw: &[u8], max_body: usize) -> Result<(RequestHead, Vec<u8>), HttpError> {
        let mut reader = std::io::Cursor::new(raw);
        let head = read_request_head(&mut reader)?;
        let body = read_request_body(&mut reader, head.content_len, max_body)?;
        Ok((head, body))
    }

    fn status_of(raw: &[u8], max_body: usize) -> &'static str {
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
            status_of(b"POST / HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\n", 1024),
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
    struct PanicFixture {
        panics: usize,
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
            let params = anthropic::parse(body.to_string().as_bytes(), false).unwrap().params;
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
    fn oversized_authorized_body_gets_413_over_http() {
        let keyed = ServeConfig { api_key: Some("secret".into()), max_body_bytes: 1024, ..Default::default() };
        let r = serve_raw(
            keyed,
            PanicFixture { panics: 0 },
            &[
                format!("POST /v1/chat/completions HTTP/1.1\r\nAuthorization: Bearer secret\r\nContent-Length: {}\r\n\r\n", 1u64 << 40),
                format!("GET /health HTTP/1.1\r\nX-Big: {}\r\n\r\n", "a".repeat(MAX_HEADER_BYTES)),
                String::from("POST /v1/chat/completions HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\n"),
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
        write!(client, "{method} {path} HTTP/1.1\r\nContent-Length: {}\r\n\r\n{body}", body.len()).unwrap();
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
        let (_, max_tokens) = parse_completion_request(body.as_bytes()).unwrap();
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
