//! `bare run` / `bench` / `chat` / `serve` for NemoChonk (`params.json` hybrid GDP+DSA).
//!
//! Built against [`NemoChonkCudaEngine`]. Speculative MTP stays behind [`MtpHook`] so
//! Wave 3A can plug `NemoChonkMtpDrafter` in with a small integration diff.

use std::collections::VecDeque;
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::time::Instant;

use bare_cuda::vmm::VmmSlabStats;
use bare_model::nemochonk_cuda::{GdpStatePtrs, NemoChonkCudaEngine, NemoChonkCudaOptions};
use bare_model::prefix_cache::ssd_cache::{
    format::{CkptId, ExecModeWire, FormatError, GuaranteeTier},
    index::{ckpt_filename, IndexError},
    inspect_v2::inspect_v2_store,
    page_state::PageMetaTable,
    sampler_bridge::runtime_build_sha256,
    v2_store::{StoreError, V2Store, V2StoreConfig},
    SsdCacheConfig,
};
use bare_model::sampling::Rng;
use bare_model::structured::{Constraints, Schema, StructuredEvent, StructuredSampler, TokenVocabulary};
use bare_model::{
    find_stop_suffix, nemochonk_checkpoint_fingerprint, reject_multimodal_inputs,
    render_nemochonk_prompt_tokens, sampling_defaults, NemoChonkChatMessage, NemoChonkChatOptions,
    NemoChonkCompatIdentity, NemoChonkConfig, NemoChonkGdpSnapshot, NemoChonkHybridAdapter,
    NemoChonkKvLayout, NemoChonkPrefixCache, NemoChonkReasoningEffort, NemoChonkSnapshot,
    NemoChonkStateDevice, NemoChonkStreamEvent, NemoChonkStreamParser, NemoChonkToolCall,
    SamplingParams, TekkenStreamDecoder, TekkenTokenizer, NEMOCHONK_PAGE_TOKENS,
};
use bare_server::checkpoints::{
    validate_checkpoint_tag, CheckpointError, CheckpointSelectorDto, CheckpointSummaryDto,
    CheckpointTierDto, RestoreCheckpointRequest, RestoreCheckpointResponse, SaveCheckpointRequest,
    SaveCheckpointResponse, VerifyCheckpointResponse,
};
use bare_server::{
    serve_http_with_config, GenerateParams, GenerateStats, InferenceBackend, ResponseFormat,
    SamplingDefaults, ServeConfig, StreamEvent, WireChat,
};
use serde_json::Value;

const DEFAULT_MAX_SEQ_LEN: usize = 32_768;
const DEFAULT_L1_BYTES: usize = 512 * 1024 * 1024;
const TEXT_ONLY_REJECT: &str =
    "NemoChonk vision/image inputs are not supported in BARE text-only v1";

/// Wave 3A fills this with `NemoChonkMtpDrafter`. Until then `--drafter mtp` still
/// runs the target path; the generate loop already calls [`MtpHook::after_target`].
#[derive(Debug, Default)]
pub struct MtpHook {
    pub enabled: bool,
}

impl MtpHook {
    pub fn after_target(&mut self, _token: u32) -> Result<(), String> {
        if !self.enabled {
            return Ok(());
        }
        // Wave 3A replaces this no-op with `NemoChonkMtpDrafter` proposals.
        Ok(())
    }
}

#[derive(Clone, Debug)]
pub struct NemoChonkCliOptions {
    pub max_seq_len: Option<usize>,
    pub max_mem_gb: Option<f64>,
    pub use_vmm_kv: bool,
    pub vmm_shrink: bool,
    pub fp8_trunk: bool,
    pub use_mtp: bool,
    pub prefix_slots: Option<usize>,
    pub ssd_cache: Option<SsdCacheConfig>,
    pub reasoning_effort: NemoChonkReasoningEffort,
    pub system: Option<String>,
    pub json_schema: Option<String>,
    pub warmup: usize,
    pub iters: usize,
}

impl Default for NemoChonkCliOptions {
    fn default() -> Self {
        Self {
            max_seq_len: None,
            max_mem_gb: None,
            use_vmm_kv: true,
            vmm_shrink: false,
            fp8_trunk: false,
            use_mtp: false,
            prefix_slots: None,
            ssd_cache: None,
            reasoning_effort: NemoChonkReasoningEffort::High,
            system: None,
            json_schema: None,
            warmup: 0,
            iters: 1,
        }
    }
}

impl NemoChonkCliOptions {
    pub fn from_vmm_env() -> Self {
        Self {
            use_vmm_kv: !bare_cuda::vmm::vmm_disabled_by_env(),
            vmm_shrink: bare_cuda::vmm::vmm_shrink_enabled_by_env(),
            ..Self::default()
        }
    }
}

pub struct RunRequest<'a> {
    pub prompt: &'a str,
    pub raw: bool,
    pub max_tokens: usize,
    pub sampling: &'a SamplingParams,
}

struct Loaded {
    engine: NemoChonkCudaEngine,
    tokenizer: TekkenTokenizer,
    cfg: NemoChonkConfig,
    tokens: Vec<u32>,
    load_ms: f64,
    opts: NemoChonkCliOptions,
    mtp: MtpHook,
}

impl Loaded {
    fn load(dir: &Path, opts: &NemoChonkCliOptions) -> Result<Self, String> {
        let t0 = Instant::now();
        let cfg = NemoChonkConfig::from_dir(dir)?;
        let tokenizer = TekkenTokenizer::from_dir(dir)?;
        let max_seq_len = opts
            .max_seq_len
            .unwrap_or(DEFAULT_MAX_SEQ_LEN)
            .min(cfg.max_position_embeddings.max(1));
        if max_seq_len == 0 {
            return Err("--max-seq-len must be > 0".into());
        }
        let cuda_opts = NemoChonkCudaOptions {
            max_seq_len,
            use_vmm_kv: opts.use_vmm_kv,
            vmm_shrink: opts.vmm_shrink,
            use_cuda_graph: true,
            max_mem_gb: opts.max_mem_gb,
        };
        let engine = NemoChonkCudaEngine::load(dir, cuda_opts)?;
        Ok(Self {
            engine,
            tokenizer,
            cfg,
            tokens: Vec::new(),
            load_ms: t0.elapsed().as_secs_f64() * 1000.0,
            opts: opts.clone(),
            mtp: MtpHook {
                enabled: opts.use_mtp,
            },
        })
    }

    fn reset(&mut self) -> Result<(), String> {
        self.engine.reset_caches()?;
        self.tokens.clear();
        Ok(())
    }

    fn prefix_reuse_len(&self, prompt: &[u32]) -> usize {
        let n = self
            .tokens
            .iter()
            .zip(prompt)
            .take_while(|(a, b)| a == b)
            .count();
        if n == self.tokens.len() && n < prompt.len() {
            n
        } else {
            0
        }
    }

    fn prefill_from(&mut self, prompt: &[u32], reuse: usize) -> Result<(), String> {
        if reuse == 0 {
            self.reset()?;
        } else if reuse != self.tokens.len() {
            self.reset()?;
            return self.prefill_from(prompt, 0);
        }
        if reuse >= prompt.len() {
            return Err("prompt leaves no suffix after prefix reuse".into());
        }
        self.engine.prefill(&prompt[reuse..])?;
        self.tokens = prompt.to_vec();
        Ok(())
    }
}

/// SHA-256 over little-endian generated token ids, hex-encoded.
pub fn output_hash(ids: &[u32]) -> String {
    let mut bytes = Vec::with_capacity(ids.len() * 4);
    for id in ids {
        bytes.extend_from_slice(&id.to_le_bytes());
    }
    hex_encode(&sha256(&bytes))
}

/// Map `bare chat --reasoning-effort` onto the float `nemochonk_reasoning_effort` expects.
/// CLI `"high"` parses as `0.9` for Inkling/Qwen4; NemoChonk treats `0.9` as `"max"`.
pub fn chat_effort(cli_effort: f32, explicit: bool) -> f32 {
    if !explicit {
        return 0.7;
    }
    if (cli_effort - 0.9).abs() < f32::EPSILON {
        0.7
    } else {
        cli_effort
    }
}

pub fn parse_reasoning_effort(value: Option<&str>) -> Result<NemoChonkReasoningEffort, String> {
    let Some(raw) = value.map(str::trim).filter(|s| !s.is_empty()) else {
        return Ok(NemoChonkReasoningEffort::High);
    };
    match raw.to_ascii_lowercase().as_str() {
        "none" | "off" => Ok(NemoChonkReasoningEffort::None),
        "low" | "minimal" => Ok(NemoChonkReasoningEffort::Low),
        "high" | "medium" => Ok(NemoChonkReasoningEffort::High),
        "max" | "xhigh" => Ok(NemoChonkReasoningEffort::Max),
        other => match other.parse::<f32>() {
            Ok(v) if v <= 0.0 => Ok(NemoChonkReasoningEffort::None),
            Ok(v) if v <= 0.35 => Ok(NemoChonkReasoningEffort::Low),
            Ok(v) if v <= 0.85 => Ok(NemoChonkReasoningEffort::High),
            Ok(_) => Ok(NemoChonkReasoningEffort::Max),
            Err(_) => Err(format!(
                "--reasoning-effort must be none|low|high|max or a number, got {raw:?}"
            )),
        },
    }
}

pub fn sampling_from_params(params: &GenerateParams) -> SamplingParams {
    SamplingParams {
        temperature: params.temperature,
        top_p: params.top_p,
        top_k: params.top_k,
        min_p: params.min_p,
        presence_penalty: params.presence_penalty,
        repetition_penalty: params.repetition_penalty,
        seed: params.seed,
        stop: params.stop.clone(),
    }
}

pub fn apply_serve_sampling_defaults(defaults: &mut SamplingDefaults) {
    let recommended = sampling_defaults();
    if defaults.temperature.is_none() {
        defaults.temperature = Some(recommended.temperature);
    }
    if defaults.top_p.is_none() {
        defaults.top_p = Some(recommended.top_p);
    }
    if defaults.min_p.is_none() {
        defaults.min_p = Some(recommended.min_p);
    }
}

fn effort_from_params(params: &GenerateParams) -> NemoChonkReasoningEffort {
    match params.nemochonk_reasoning_effort() {
        "none" => NemoChonkReasoningEffort::None,
        "low" => NemoChonkReasoningEffort::Low,
        "max" => NemoChonkReasoningEffort::Max,
        _ => NemoChonkReasoningEffort::High,
    }
}

fn content_text(content: &Value) -> Result<String, String> {
    match content {
        Value::Null => Ok(String::new()),
        Value::String(s) => Ok(s.clone()),
        Value::Array(parts) => {
            let mut out = String::new();
            for part in parts {
                if part_is_image(part) {
                    return Err(TEXT_ONLY_REJECT.into());
                }
                if let Some(text) = part.get("text").and_then(Value::as_str) {
                    out.push_str(text);
                } else if let Some(text) = part.as_str() {
                    out.push_str(text);
                }
            }
            Ok(out)
        }
        other => Ok(other.to_string()),
    }
}

fn part_is_image(part: &Value) -> bool {
    let kind = part.get("type").and_then(Value::as_str).unwrap_or("");
    matches!(
        kind,
        "image" | "image_url" | "input_image" | "image_file" | "video" | "input_video"
    ) || part.get("image_url").is_some()
        || part.get("image").is_some()
}

fn reject_message_images(messages: &[Value]) -> Result<(), String> {
    for message in messages {
        if let Some(Value::Array(parts)) = message.get("content") {
            if parts.iter().any(part_is_image) {
                return Err(TEXT_ONLY_REJECT.into());
            }
        }
        if message.get("image_url").is_some() || message.get("images").is_some() {
            return Err(TEXT_ONLY_REJECT.into());
        }
    }
    Ok(())
}

fn parse_tool_arguments(value: &Value) -> Value {
    match value {
        Value::String(s) => serde_json::from_str(s).unwrap_or_else(|_| Value::String(s.clone())),
        other => other.clone(),
    }
}

fn assistant_tool_calls(message: &Value) -> Vec<NemoChonkToolCall> {
    let mut calls = Vec::new();
    if let Some(items) = message.get("tool_calls").and_then(Value::as_array) {
        for item in items {
            let function = item.get("function").unwrap_or(item);
            let name = function
                .get("name")
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_string();
            let arguments = parse_tool_arguments(function.get("arguments").unwrap_or(&Value::Null));
            let call_id = item
                .get("id")
                .and_then(Value::as_str)
                .map(str::to_string);
            calls.push(NemoChonkToolCall {
                name,
                arguments,
                call_id,
            });
        }
    }
    if let Some(parts) = message.get("content").and_then(Value::as_array) {
        for part in parts {
            if part.get("type").and_then(Value::as_str) == Some("tool_use") {
                calls.push(NemoChonkToolCall {
                    name: part
                        .get("name")
                        .and_then(Value::as_str)
                        .unwrap_or("")
                        .to_string(),
                    arguments: part.get("input").cloned().unwrap_or(Value::Null),
                    call_id: part.get("id").and_then(Value::as_str).map(str::to_string),
                });
            }
        }
    }
    calls
}

/// Convert OpenAI / Anthropic wire messages into NemoChonk chat turns.
pub fn chat_messages_from_wire(messages: &[Value]) -> Result<Vec<NemoChonkChatMessage>, String> {
    reject_message_images(messages)?;
    let mut out = Vec::new();
    for message in messages {
        let role = message
            .get("role")
            .and_then(Value::as_str)
            .unwrap_or("user");
        match role {
            "system" | "developer" => {
                out.push(NemoChonkChatMessage::System(content_text(
                    message.get("content").unwrap_or(&Value::Null),
                )?));
            }
            "user" => {
                if let Some(parts) = message.get("content").and_then(Value::as_array) {
                    let mut text = String::new();
                    for part in parts {
                        match part.get("type").and_then(Value::as_str) {
                            Some("tool_result") => {
                                out.push(NemoChonkChatMessage::Tool {
                                    content: content_text(part.get("content").unwrap_or(&Value::Null))?,
                                    call_id: part
                                        .get("tool_use_id")
                                        .and_then(Value::as_str)
                                        .map(str::to_string),
                                });
                            }
                            _ => {
                                if part_is_image(part) {
                                    return Err(TEXT_ONLY_REJECT.into());
                                }
                                if let Some(t) = part.get("text").and_then(Value::as_str) {
                                    text.push_str(t);
                                }
                            }
                        }
                    }
                    if !text.is_empty() || parts.is_empty() {
                        out.push(NemoChonkChatMessage::User(text));
                    }
                } else {
                    out.push(NemoChonkChatMessage::User(content_text(
                        message.get("content").unwrap_or(&Value::Null),
                    )?));
                }
            }
            "assistant" => {
                let reasoning = message
                    .get("reasoning")
                    .or_else(|| message.get("reasoning_content"))
                    .and_then(Value::as_str)
                    .map(str::to_string);
                let mut content = String::new();
                if let Some(parts) = message.get("content").and_then(Value::as_array) {
                    for part in parts {
                        if part.get("type").and_then(Value::as_str) == Some("thinking")
                            || part.get("type").and_then(Value::as_str) == Some("reasoning")
                        {
                            continue;
                        }
                        if part_is_image(part) {
                            return Err(TEXT_ONLY_REJECT.into());
                        }
                        if let Some(t) = part.get("text").and_then(Value::as_str) {
                            content.push_str(t);
                        }
                    }
                } else {
                    content = content_text(message.get("content").unwrap_or(&Value::Null))?;
                }
                out.push(NemoChonkChatMessage::Assistant {
                    content,
                    reasoning,
                    tool_calls: assistant_tool_calls(message),
                });
            }
            "tool" => {
                out.push(NemoChonkChatMessage::Tool {
                    content: content_text(message.get("content").unwrap_or(&Value::Null))?,
                    call_id: message
                        .get("tool_call_id")
                        .and_then(Value::as_str)
                        .map(str::to_string),
                });
            }
            other => return Err(format!("unsupported chat role {other:?}")),
        }
    }
    Ok(out)
}

fn tools_from_params(params: &GenerateParams, wire: Option<&WireChat>) -> Result<Option<Vec<Value>>, String> {
    if let Some(wire) = wire {
        return wire
            .tools_json
            .as_deref()
            .map(serde_json::from_str)
            .transpose()
            .map_err(|e| e.to_string());
    }
    Ok(params.tools.clone())
}

fn messages_from_params(params: &GenerateParams, wire: Option<&WireChat>) -> Result<Vec<Value>, String> {
    if let Some(wire) = wire {
        return serde_json::from_str(&wire.messages_json).map_err(|e| e.to_string());
    }
    if !params.messages.is_empty() {
        return Ok(params.messages.clone());
    }
    Ok(vec![serde_json::json!({"role": "user", "content": params.prompt})])
}

fn schema_value(format: &ResponseFormat) -> Result<Option<Value>, String> {
    match format {
        ResponseFormat::Text => Ok(None),
        ResponseFormat::JsonObject => Ok(Some(serde_json::json!({"type": "object"}))),
        ResponseFormat::JsonSchema(value) => Ok(Some(value.clone())),
    }
}

fn constraints_for(format: &ResponseFormat) -> Result<Option<Constraints>, String> {
    let Some(value) = schema_value(format)? else {
        return Ok(None);
    };
    match Schema::compile(&value)? {
        Schema::Constraints(rules) => Ok(Some(*rules)),
        Schema::Any => Ok(Some(Constraints::default())),
        Schema::Never => Err("json schema rejects every value".into()),
    }
}

pub fn map_stream_event(event: NemoChonkStreamEvent, tool_index: &mut usize) -> StreamEvent {
    match event {
        NemoChonkStreamEvent::Reasoning(text) => StreamEvent::Reasoning(text),
        NemoChonkStreamEvent::Content(text) => StreamEvent::Content(text),
        NemoChonkStreamEvent::ToolCall { name, arguments } => {
            let index = *tool_index;
            *tool_index += 1;
            StreamEvent::ToolCall {
                index,
                id: format!("nemochonk-call-{index}"),
                name,
                arguments,
            }
        }
    }
}

fn render_run_prompt(
    tok: &TekkenTokenizer,
    prompt: &str,
    raw: bool,
    opts: &NemoChonkCliOptions,
) -> Result<Vec<u32>, String> {
    if raw {
        return tok.encode(prompt, true);
    }
    let mut messages = Vec::new();
    if let Some(system) = &opts.system {
        messages.push(NemoChonkChatMessage::System(system.clone()));
    }
    messages.push(NemoChonkChatMessage::User(prompt.to_string()));
    let json_schema = match &opts.json_schema {
        Some(spec) => Some(load_schema_value(spec)?),
        None => None,
    };
    render_nemochonk_prompt_tokens(
        tok,
        &messages,
        &NemoChonkChatOptions {
            reasoning_effort: opts.reasoning_effort,
            json_schema,
            tools: None,
            add_generation_prompt: true,
        },
    )
}

fn load_schema_value(spec: &str) -> Result<Value, String> {
    if spec.trim_start().starts_with('{') {
        serde_json::from_str(spec).map_err(|e| e.to_string())
    } else {
        let bytes = std::fs::read(spec).map_err(|e| format!("{spec}: {e}"))?;
        serde_json::from_slice(&bytes).map_err(|e| e.to_string())
    }
}

struct GenResult {
    token_ids: Vec<u32>,
    text: String,
    prefill_ms: f64,
    decode_ms: f64,
    decode_tok_s: f64,
    ttft_ms: f64,
}

fn argmax_token(logits: &[f32], vocab: usize) -> u32 {
    let n = vocab.min(logits.len());
    let mut best = 0u32;
    let mut score = f32::NEG_INFINITY;
    for (i, &v) in logits.iter().take(n).enumerate() {
        if v > score {
            score = v;
            best = i as u32;
        }
    }
    best
}

fn generate(
    loaded: &mut Loaded,
    prompt: &[u32],
    max_new: usize,
    sampling: &SamplingParams,
    schema: Option<&Constraints>,
    allow_thinking: bool,
    mut on_token: impl FnMut(u32, &str) -> Result<bool, String>,
) -> Result<GenResult, String> {
    let reuse = loaded.prefix_reuse_len(prompt);
    let t_pre = Instant::now();
    loaded.prefill_from(prompt, reuse)?;
    let prefill_ms = t_pre.elapsed().as_secs_f64() * 1000.0;
    let vocab = loaded.engine.vocab_size();
    let eos = loaded.tokenizer.eos_id()?;
    let mut rng = Rng::from_seed(sampling.seed);
    let mut history = sampling.history(prompt);
    let vocabulary = if schema.is_some() {
        Some(TokenVocabulary::from_tekken(&loaded.tokenizer)?)
    } else {
        None
    };
    let mut structured = match (schema, vocabulary.as_ref()) {
        (Some(constraints), Some(vocab_table)) => {
            let mut sampler = StructuredSampler::for_nemochonk(
                vocab_table,
                constraints,
                sampling.clone(),
                allow_thinking,
            )?;
            sampler.set_history(sampling.history(prompt));
            Some(sampler)
        }
        _ => None,
    };
    let mut decoder = TekkenStreamDecoder::new();
    let mut token_ids = Vec::new();
    let mut text = String::new();
    let mut stop_tail = String::new();
    let t_dec = Instant::now();
    let mut first: Option<Instant> = None;
    let limit = max_new.min(loaded.engine.max_seq_len().saturating_sub(loaded.engine.pos()));
    for step in 0..limit {
        let logits = loaded.engine.logits();
        let token = if let Some(sampler) = structured.as_mut() {
            sampler.next(logits, vocab, sampling)?
        } else if sampling.is_greedy() {
            argmax_token(logits, vocab)
        } else {
            sampling.sample(logits, vocab, &history, &mut rng)
        };
        first.get_or_insert_with(Instant::now);
        token_ids.push(token);
        history.push(token);
        loaded.mtp.after_target(token)?;
        let piece = decoder.push(&loaded.tokenizer, token, true)?;
        text.push_str(&piece);
        if !on_token(token, &piece)? {
            break;
        }
        if let Some(sampler) = structured.as_mut() {
            if matches!(sampler.accept(token)?, StructuredEvent::End) {
                break;
            }
        }
        if token == eos {
            break;
        }
        if !sampling.stop.is_empty() {
            stop_tail.push_str(&piece);
            if find_stop_suffix(&stop_tail, &sampling.stop).is_some() {
                break;
            }
        }
        if step + 1 >= limit {
            break;
        }
        loaded.engine.decode_step(token)?;
        loaded.tokens.push(token);
    }
    text.push_str(&decoder.flush());
    let decode_ms = t_dec.elapsed().as_secs_f64() * 1000.0;
    let decode_tok_s = if token_ids.len() > 1 && decode_ms > 0.0 {
        (token_ids.len() - 1) as f64 / (decode_ms / 1000.0)
    } else {
        0.0
    };
    let ttft_ms = first
        .map(|t| t.duration_since(t_pre).as_secs_f64() * 1000.0)
        .unwrap_or(prefill_ms);
    Ok(GenResult {
        token_ids,
        text,
        prefill_ms,
        decode_ms,
        decode_tok_s,
        ttft_ms,
    })
}

fn print_split_output(text: &str) {
    let mut rest = text;
    while let Some(start) = rest.find("[THINK]") {
        print!("{}", &rest[..start]);
        rest = &rest[start + "[THINK]".len()..];
        if let Some(end) = rest.find("[/THINK]") {
            eprint!("\x1b[2m{}\x1b[0m", &rest[..end]);
            rest = &rest[end + "[/THINK]".len()..];
        } else {
            eprint!("\x1b[2m{rest}\x1b[0m");
            rest = "";
            break;
        }
    }
    println!("{rest}");
}

fn print_vmm(stats: VmmSlabStats) {
    println!(
        "VMM KV     : committed {} reserved {} peak {}",
        crate::vmm_cli::format_bytes_human(stats.committed_bytes as u64),
        crate::vmm_cli::format_bytes_human(stats.reserved_bytes as u64),
        crate::vmm_cli::format_bytes_human(stats.peak_committed_bytes as u64),
    );
}

pub fn run_nemochonk(dir: &Path, opts: &NemoChonkCliOptions, req: &RunRequest<'_>) -> Result<(), String> {
    reject_multimodal_inputs(0, 0)?;
    let mut loaded = Loaded::load(dir, opts)?;
    let prompt = render_run_prompt(&loaded.tokenizer, req.prompt, req.raw, opts)?;
    let schema_owned = match &opts.json_schema {
        Some(spec) => Some(constraints_for(&ResponseFormat::JsonSchema(load_schema_value(spec)?))?),
        None => None,
    };
    let schema = schema_owned.as_ref().and_then(|s| s.as_ref());
    let result = generate(
        &mut loaded,
        &prompt,
        req.max_tokens,
        req.sampling,
        schema,
        opts.reasoning_effort != NemoChonkReasoningEffort::None && !req.raw,
        |_, _| Ok(true),
    )?;
    print_split_output(&result.text);
    let prefill_tok_s = prompt.len() as f64 / (result.prefill_ms / 1000.0).max(f64::EPSILON);
    println!("=== BARE Inference (nemochonk) ===");
    println!("Cold Load  : {:.1} ms", loaded.load_ms);
    println!("Prompt Toks: {}", prompt.len());
    println!(
        "Prefill    : {:.1} ms ({:.2} tok/s)",
        result.prefill_ms, prefill_tok_s
    );
    println!(
        "Decode     : {} tokens in {:.1} ms ({:.2} tok/s)",
        result.token_ids.len(),
        result.decode_ms,
        result.decode_tok_s
    );
    println!("TTFT       : {:.1} ms", result.ttft_ms);
    println!("Total toks : {}", prompt.len() + result.token_ids.len());
    print_vmm(loaded.engine.vmm_stats());
    println!("Output Hash: {}", output_hash(&result.token_ids));
    Ok(())
}

pub fn bench_nemochonk(
    dir: &Path,
    opts: &NemoChonkCliOptions,
    req: &RunRequest<'_>,
    presentation: crate::bench_cli::Presentation,
    json_out: Option<&str>,
) -> Result<String, String> {
    let mut loaded = Loaded::load(dir, opts)?;
    let prompt = render_run_prompt(&loaded.tokenizer, req.prompt, req.raw, opts)?;
    let sampling = SamplingParams::default();
    for _ in 0..opts.warmup {
        loaded.reset()?;
        let _ = generate(
            &mut loaded,
            &prompt,
            req.max_tokens.min(16),
            &sampling,
            None,
            false,
            |_, _| Ok(true),
        )?;
    }
    let mut samples = Vec::new();
    let mut hashes = Vec::new();
    let iters = opts.iters.max(1);
    for _ in 0..iters {
        loaded.reset()?;
        let t = Instant::now();
        let result = generate(
            &mut loaded,
            &prompt,
            req.max_tokens,
            &sampling,
            None,
            false,
            |_, _| Ok(true),
        )?;
        hashes.push(output_hash(&result.token_ids));
        let prefill_tok_s = prompt.len() as f64 / (result.prefill_ms / 1000.0).max(f64::EPSILON);
        samples.push(crate::bench_cli::IterStat {
            solospec: None,
            prompt_tokens: prompt.len(),
            cached_tokens: 0,
            output_tokens: result.token_ids.len(),
            decode_tok_s: result.decode_tok_s,
            ttft_ms: result.ttft_ms,
            took_ms: t.elapsed().as_secs_f64() * 1000.0,
            prefill_tok_s,
            accept_rate_pct: 0.0,
            mean_k: 0.0,
            decode_gpu_joules: None,
            decode_gpu_watts: None,
            gpu_tok_per_j: None,
            gpu_energy_method: None,
        });
    }
    let hash = if hashes.iter().all(|h| h == &hashes[0]) {
        hashes[0].clone()
    } else {
        "varies".into()
    };
    let stats = loaded.engine.vmm_stats();
    let json = serde_json::json!({
        "model": dir.to_string_lossy(),
        "spec": opts.use_mtp,
        "fp8_trunk": opts.fp8_trunk,
        "prompt_tokens": prompt.len(),
        "completion_tokens": samples.last().map(|s| s.output_tokens).unwrap_or(0),
        "cold_load_ms": loaded.load_ms,
        "ttft_ms": samples.iter().map(|s| s.ttft_ms).sum::<f64>() / iters as f64,
        "prefill_tok_s": samples.iter().map(|s| s.prefill_tok_s).sum::<f64>() / iters as f64,
        "decode_tok_s": samples.iter().map(|s| s.decode_tok_s).sum::<f64>() / iters as f64,
        "output_hash": hash,
        "vmm_committed_bytes": stats.committed_bytes,
        "vmm_reserved_bytes": stats.reserved_bytes,
        "vmm_peak_committed_bytes": stats.peak_committed_bytes,
        "warmup": opts.warmup,
        "iters": iters,
    });
    let prefix = format!("Output Hash: {hash}\n");
    let report = crate::bench_cli::LocalReport {
        model_id: crate::bench_cli::path_label(dir),
        mode_summary: crate::bench_cli::join_mode("local", &[], opts.warmup, iters),
        iterations: samples,
        cold_load_ms: loaded.load_ms,
        output_hash: Some(hash),
        provenance: crate::bench_cli::local_provenance(dir, opts.use_mtp),
        json,
        presentation,
    };
    let report = match json_out {
        Some(path) => crate::bench_cli::render_local_file(report, path)?,
        None => crate::bench_cli::render_local(report),
    };
    Ok(prefix + &report)
}

/// Device bridge over the public CUDA engine pointers. Wave 3A can replace this
/// with `impl NemoChonkStateDevice for NemoChonkCudaEngine`.
pub struct CudaEngineStateBridge<'a> {
    engine: &'a mut NemoChonkCudaEngine,
    layout: NemoChonkKvLayout,
    fingerprint: [u8; 32],
    planes: Vec<(u64, usize)>,
    gdp: Vec<GdpStatePtrs>,
}

impl<'a> CudaEngineStateBridge<'a> {
    pub fn new(
        engine: &'a mut NemoChonkCudaEngine,
        cfg: &NemoChonkConfig,
        fp8_trunk: bool,
        include_mtp: bool,
    ) -> Result<Self, String> {
        let layout = NemoChonkKvLayout::from_config(cfg, engine.max_seq_len(), include_mtp)?;
        let fingerprint = nemochonk_checkpoint_fingerprint(cfg, fp8_trunk, include_mtp);
        let planes = engine.kv_plane_ptrs();
        let gdp = engine.gdp_state_ptrs();
        Ok(Self {
            engine,
            layout,
            fingerprint,
            planes,
            gdp,
        })
    }

    fn engine_plane(&self, layout_plane: usize) -> Result<(u64, usize), String> {
        let n = self.layout.num_dsa;
        let engine_plane = if layout_plane < n {
            layout_plane * 2
        } else if layout_plane < n * 2 {
            (layout_plane - n) * 2 + 1
        } else {
            return Err(format!("NemoChonk plane {layout_plane} is out of range"));
        };
        self.planes
            .get(engine_plane)
            .copied()
            .ok_or_else(|| format!("missing NemoChonk engine plane {engine_plane}"))
    }
}

impl NemoChonkStateDevice for CudaEngineStateBridge<'_> {
    fn layout(&self) -> &NemoChonkKvLayout {
        &self.layout
    }

    fn fingerprint(&self) -> [u8; 32] {
        self.fingerprint
    }

    fn commit_through(&mut self, token_count: usize) -> Result<(), String> {
        if token_count > self.layout.max_seq_len {
            return Err("NemoChonk commit_through exceeds max_seq_len".into());
        }
        // Wave 3A: map restored VMM rows here, then set engine pos via adopt_restored.
        Ok(())
    }

    fn mapped_tokens(&self) -> usize {
        self.engine.pos()
    }

    fn read_plane(
        &self,
        plane: usize,
        start_token: usize,
        tokens: usize,
        dst: &mut [u8],
    ) -> Result<(), String> {
        let (ptr, row) = self.engine_plane(plane)?;
        if dst.len() != tokens * row {
            return Err("NemoChonk plane read length mismatch".into());
        }
        if tokens == 0 {
            return Ok(());
        }
        if start_token + tokens > self.mapped_tokens() {
            return Err("NemoChonk plane read exceeds mapped tokens".into());
        }
        let offset = (start_token * row) as u64;
        bare_cuda::copy_from_device_sync(dst, ptr + offset).map_err(|e| e.to_string())
    }

    fn write_plane(
        &mut self,
        plane: usize,
        start_token: usize,
        tokens: usize,
        src: &[u8],
    ) -> Result<(), String> {
        let (ptr, row) = self.engine_plane(plane)?;
        if src.len() != tokens * row {
            return Err("NemoChonk plane write length mismatch".into());
        }
        if tokens == 0 {
            return Ok(());
        }
        let offset = (start_token * row) as u64;
        bare_cuda::copy_to_device_sync(ptr + offset, src).map_err(|e| e.to_string())
    }

    fn snapshot_gdp(&self) -> Result<NemoChonkGdpSnapshot, String> {
        let mut snap = NemoChonkGdpSnapshot::zeroed(&self.layout);
        if self.gdp.len() != self.layout.num_gdp {
            return Err("NemoChonk GDP layer count mismatch".into());
        }
        for (i, ptrs) in self.gdp.iter().enumerate() {
            snap.conv[i].resize(ptrs.conv_bytes, 0);
            snap.ssm[i].resize(ptrs.recurrent_bytes, 0);
            bare_cuda::copy_from_device_sync(&mut snap.conv[i], ptrs.conv).map_err(|e| e.to_string())?;
            bare_cuda::copy_from_device_sync(&mut snap.ssm[i], ptrs.recurrent)
                .map_err(|e| e.to_string())?;
        }
        snap.check(&self.layout)?;
        Ok(snap)
    }

    fn restore_gdp(&mut self, snap: &NemoChonkGdpSnapshot) -> Result<(), String> {
        snap.check(&self.layout)?;
        for (i, ptrs) in self.gdp.iter().enumerate() {
            bare_cuda::copy_to_device_sync(ptrs.conv, &snap.conv[i]).map_err(|e| e.to_string())?;
            bare_cuda::copy_to_device_sync(ptrs.recurrent, &snap.ssm[i]).map_err(|e| e.to_string())?;
        }
        Ok(())
    }
}

fn checkpoint_error(error: StoreError) -> CheckpointError {
    use CheckpointError as E;
    let message = error.to_string();
    match error {
        StoreError::Index(IndexError::CheckpointNotFound) => E::NotFound(message),
        StoreError::Index(IndexError::InvalidTag(tag)) => E::InvalidTag(tag),
        StoreError::Index(
            IndexError::StoreLocked
            | IndexError::NeedsRecovery
            | IndexError::CommitOutcomeUnknown(_)
            | IndexError::SegmentInUse(_),
        )
        | StoreError::Lock(_) => E::Busy(message),
        StoreError::Format(FormatError::Incompatible { reason }) => E::Incompatible(reason),
        StoreError::Io(_) | StoreError::Index(IndexError::Io(_)) | StoreError::Format(FormatError::Io(_)) => {
            E::Io(message)
        }
        StoreError::Source(_) => E::Io(message),
        StoreError::Index(_) | StoreError::Page(_) | StoreError::Format(_) | StoreError::Invalid(_) => {
            E::Integrity(message)
        }
    }
}

fn model_tier(tier: CheckpointTierDto) -> GuaranteeTier {
    match tier {
        CheckpointTierDto::ContextOnly => GuaranteeTier::ContextOnly,
        CheckpointTierDto::KvRestore => GuaranteeTier::KvRestore,
        CheckpointTierDto::BitwiseContinuation => GuaranteeTier::BitwiseContinuation,
    }
}

fn wire_tier(tier: GuaranteeTier) -> CheckpointTierDto {
    match tier {
        GuaranteeTier::ContextOnly => CheckpointTierDto::ContextOnly,
        GuaranteeTier::KvRestore => CheckpointTierDto::KvRestore,
        GuaranteeTier::BitwiseContinuation => CheckpointTierDto::BitwiseContinuation,
    }
}

fn selector(sel: &CheckpointSelectorDto) -> Result<bare_model::prefix_cache::ssd_cache::v2_store::V2Selector<'_>, CheckpointError> {
    match sel {
        CheckpointSelectorDto::Id(0) => Err(CheckpointError::NotFound("zero checkpoint id".into())),
        CheckpointSelectorDto::Id(id) => {
            Ok(bare_model::prefix_cache::ssd_cache::v2_store::V2Selector::Id(CkptId(*id)))
        }
        CheckpointSelectorDto::Tag(tag) => {
            validate_checkpoint_tag(tag)?;
            Ok(bare_model::prefix_cache::ssd_cache::v2_store::V2Selector::Tag(tag))
        }
    }
}

fn checkpoint_summary(
    store: &V2Store,
    dir: &Path,
    id: CkptId,
    tag: Option<String>,
) -> Result<CheckpointSummaryDto, CheckpointError> {
    let m = store.manifest(id).map_err(checkpoint_error)?;
    let bytes = dir
        .join("ckpt")
        .join(ckpt_filename(id.0))
        .metadata()
        .map_err(|e| CheckpointError::Io(e.to_string()))?
        .len();
    Ok(CheckpointSummaryDto {
        id: id.0,
        parent_id: m.parent_ckpt_id.map(|p| p.0),
        tag,
        tier: wire_tier(m.recorded_tier),
        created_unix_ms: m.created_unix_ms,
        committed_tokens: m.committed_tokens.len() as u32,
        stored_bytes: bytes + m.page_refs.len() as u64 * m.compat.stored_page_bytes as u64,
        pinned: true,
    })
}

struct Checkpoints {
    store: Mutex<V2Store>,
    dir: PathBuf,
    identity: NemoChonkCompatIdentity,
    meta: PageMetaTable,
}

impl Checkpoints {
    fn open(cfg: &SsdCacheConfig, fp8_trunk: bool, capacity: usize) -> Result<Self, String> {
        let store = V2Store::open_with_config(V2StoreConfig {
            dir: cfg.dir.clone(),
            max_bytes: cfg.max_bytes,
            ..Default::default()
        })
        .map_err(|e| e.to_string())?;
        Ok(Self {
            store: Mutex::new(store),
            dir: cfg.dir.clone(),
            identity: NemoChonkCompatIdentity {
                exec_mode: ExecModeWire::Exact,
                fp8_trunk,
                sm_arch_code: 1210,
                adapter_fp: [0; 16],
                runtime_build_sha256: runtime_build_sha256(),
            },
            meta: PageMetaTable::new(capacity.div_ceil(NEMOCHONK_PAGE_TOKENS)),
        })
    }
}

/// HTTP / direct-chat backend for one NemoChonk sequence.
pub struct NemoChonkBackend {
    loaded: Loaded,
    model_id: String,
    prefix: NemoChonkPrefixCache,
    /// Token prefixes kept for ContextOnly L1 reuse until Wave 3A can adopt restored KV.
    l1_prefixes: VecDeque<Vec<u32>>,
    v2: Option<Checkpoints>,
    pending_checkpoint: bool,
}

impl NemoChonkBackend {
    pub fn load(dir: &Path, model_id: String, opts: &NemoChonkCliOptions) -> Result<Self, String> {
        let loaded = Loaded::load(dir, opts)?;
        let fingerprint =
            nemochonk_checkpoint_fingerprint(&loaded.cfg, opts.fp8_trunk, opts.use_mtp);
        let l1_bytes = match opts.prefix_slots {
            Some(0) => 1,
            Some(n) => DEFAULT_L1_BYTES.saturating_mul(n.max(1)),
            None => DEFAULT_L1_BYTES,
        };
        let v2 = match &opts.ssd_cache {
            Some(ssd) => Some(Checkpoints::open(ssd, opts.fp8_trunk, loaded.engine.max_seq_len())?),
            None => None,
        };
        let l2 = None;
        let prefix = NemoChonkPrefixCache::new(l1_bytes, fingerprint, l2)?;
        Ok(Self {
            loaded,
            model_id,
            prefix,
            l1_prefixes: VecDeque::new(),
            v2,
            pending_checkpoint: false,
        })
    }

    pub fn capacity(&self) -> usize {
        self.loaded.engine.max_seq_len()
    }

    fn request_tokens(
        &self,
        params: &GenerateParams,
        wire: Option<&WireChat>,
    ) -> Result<Vec<u32>, String> {
        if !params.image_urls.is_empty() {
            return Err(TEXT_ONLY_REJECT.into());
        }
        reject_multimodal_inputs(params.image_urls.len(), 0).map_err(|_| TEXT_ONLY_REJECT.to_string())?;
        if let Some(ids) = &params.prompt_ids {
            return Ok(ids.clone());
        }
        if params.is_chat {
            let messages = messages_from_params(params, wire)?;
            let chat = chat_messages_from_wire(&messages)?;
            let tools = tools_from_params(params, wire)?;
            render_nemochonk_prompt_tokens(
                &self.loaded.tokenizer,
                &chat,
                &NemoChonkChatOptions {
                    reasoning_effort: effort_from_params(params),
                    json_schema: schema_value(&params.response_format)?,
                    tools,
                    add_generation_prompt: true,
                },
            )
        } else {
            self.loaded.tokenizer.encode(&params.prompt, true)
        }
    }

    fn l1_enabled(&self) -> bool {
        self.loaded.opts.prefix_slots != Some(0)
    }

    fn l1_capacity(&self) -> usize {
        self.loaded.opts.prefix_slots.unwrap_or(8).max(1)
    }

    fn remember_l1_tokens(&mut self) {
        if !self.l1_enabled() || self.loaded.tokens.is_empty() {
            return;
        }
        let tokens = self.loaded.tokens.clone();
        if let Some(pos) = self.l1_prefixes.iter().position(|entry| entry == &tokens) {
            if let Some(hit) = self.l1_prefixes.remove(pos) {
                self.l1_prefixes.push_back(hit);
            }
            return;
        }
        self.l1_prefixes.push_back(tokens);
        while self.l1_prefixes.len() > self.l1_capacity() {
            self.l1_prefixes.pop_front();
        }
    }

    fn best_l1_tokens(&self, prompt: &[u32]) -> Option<Vec<u32>> {
        self.l1_prefixes
            .iter()
            .filter(|tokens| {
                !tokens.is_empty() && prompt.len() > tokens.len() && prompt.starts_with(tokens)
            })
            .max_by_key(|tokens| tokens.len())
            .cloned()
    }

    fn maybe_restore_l1(&mut self, prompt: &[u32]) -> Result<usize, String> {
        let live = self.loaded.prefix_reuse_len(prompt);
        if live > 0 {
            return Ok(live);
        }
        if !self.l1_enabled() {
            return Ok(0);
        }
        if let Some((index, _)) = self.prefix.best(prompt) {
            let include_mtp = self.loaded.opts.use_mtp;
            let fp8 = self.loaded.opts.fp8_trunk;
            let cfg = self.loaded.cfg.clone();
            if let Ok(mut bridge) =
                CudaEngineStateBridge::new(&mut self.loaded.engine, &cfg, fp8, include_mtp)
            {
                if let Ok((tokens, n)) = self.prefix.restore(index, &mut bridge) {
                    if n > 0 && prompt.starts_with(&tokens) {
                        // Engine pos cannot be adopted yet; reprefill keeps decode correct.
                        self.loaded.reset()?;
                        self.loaded.prefill_from(&tokens, 0)?;
                        return Ok(n.min(prompt.len().saturating_sub(1)));
                    }
                }
            }
        }
        if let Some(tokens) = self.best_l1_tokens(prompt) {
            let n = tokens.len();
            self.loaded.reset()?;
            self.loaded.prefill_from(&tokens, 0)?;
            return Ok(n.min(prompt.len().saturating_sub(1)));
        }
        Ok(0)
    }

    fn capture_l1(&mut self) {
        self.remember_l1_tokens();
        if self.loaded.tokens.is_empty() {
            return;
        }
        let include_mtp = self.loaded.opts.use_mtp;
        let fp8 = self.loaded.opts.fp8_trunk;
        let cfg = self.loaded.cfg.clone();
        let fingerprint = self.prefix.fingerprint();
        let tokens = self.loaded.tokens.clone();
        if let Ok(bridge) =
            CudaEngineStateBridge::new(&mut self.loaded.engine, &cfg, fp8, include_mtp)
        {
            if let Ok(snap) = NemoChonkSnapshot::capture(&bridge, &tokens, fingerprint) {
                let _ = self.prefix.put(snap);
            }
        }
    }

    fn run_wire(
        &mut self,
        params: &GenerateParams,
        wire: Option<&WireChat>,
        on_event: &mut dyn FnMut(StreamEvent) -> bool,
    ) -> Result<GenerateStats, String> {
        let t_request = Instant::now();
        let prompt = self.request_tokens(params, wire)?;
        if prompt.is_empty() {
            return Err("empty NemoChonk prompt".into());
        }
        if prompt.len() >= self.loaded.engine.max_seq_len() {
            return Err(format!(
                "prompt of {} tokens leaves no room in max_seq_len {}",
                prompt.len(),
                self.loaded.engine.max_seq_len()
            ));
        }
        let mut reuse = self.maybe_restore_l1(&prompt)?;
        if reuse == 0 {
            self.loaded.reset()?;
        }
        reuse = self.loaded.prefix_reuse_len(&prompt);
        let mut stats = GenerateStats {
            prompt_tokens: prompt.len(),
            cached_tokens: reuse,
            finish_reason: "length".into(),
            prefix_cache_hit: Some(reuse > 0),
            ..GenerateStats::default()
        };
        if !on_event(StreamEvent::Start {
            prompt_tokens: prompt.len(),
            cached_tokens: reuse,
        }) {
            stats.finish_reason = "cancelled".into();
            return Ok(stats);
        }
        let sampling = sampling_from_params(params);
        let constraints = constraints_for(&params.response_format)?;
        let chat = params.is_chat;
        let allow_thinking = chat && effort_from_params(params) != NemoChonkReasoningEffort::None;
        let mut parser = NemoChonkStreamParser::new();
        let mut tool_index = 0usize;
        let mut reasoning_tokens = 0usize;
        let mut cancelled = false;
        let result = generate(
            &mut self.loaded,
            &prompt,
            params.max_tokens,
            &sampling,
            constraints.as_ref(),
            allow_thinking,
            |token, piece| {
                if !on_event(StreamEvent::OutputTokens(1)) {
                    cancelled = true;
                    return Ok(false);
                }
                stats
                    .ttft_ms
                    .get_or_insert_with(|| t_request.elapsed().as_secs_f64() * 1000.0);
                if piece.is_empty() {
                    return Ok(true);
                }
                let events = if chat {
                    parser.push(piece)
                } else {
                    vec![NemoChonkStreamEvent::Content(piece.to_string())]
                };
                for event in events {
                    if matches!(event, NemoChonkStreamEvent::Reasoning(_)) {
                        reasoning_tokens += 1;
                        if !on_event(StreamEvent::ReasoningTokens(reasoning_tokens)) {
                            cancelled = true;
                            return Ok(false);
                        }
                    }
                    if !on_event(map_stream_event(event, &mut tool_index)) {
                        cancelled = true;
                        return Ok(false);
                    }
                }
                let _ = token;
                Ok(true)
            },
        )?;
        if chat {
            for event in parser.finish() {
                let _ = on_event(map_stream_event(event, &mut tool_index));
            }
        }
        stats.completion_tokens = result.token_ids.len();
        stats.decode_tok_s = Some(result.decode_tok_s);
        stats.reasoning_tokens = chat.then_some(reasoning_tokens);
        if cancelled {
            stats.finish_reason = "cancelled".into();
        } else if result.token_ids.len() < params.max_tokens {
            stats.finish_reason = "stop".into();
        }
        self.pending_checkpoint = true;
        Ok(stats)
    }
}

impl InferenceBackend for NemoChonkBackend {
    fn model_id(&self) -> &str {
        &self.model_id
    }

    fn default_reasoning_effort() -> Option<f32>
    where
        Self: Sized,
    {
        Some(0.7)
    }

    fn max_seq_len(&self) -> Option<usize> {
        Some(self.loaded.engine.max_seq_len())
    }

    fn worker_start(&mut self) {
        let _ = bare_runtime::affinity::pin_current_thread_to_p_cores();
    }

    fn vmm_stats(&self) -> Option<bare_server::VmmMetricsSnapshot> {
        let stats = self.loaded.engine.vmm_stats();
        Some(bare_server::VmmMetricsSnapshot {
            reserved_virtual_bytes: stats.reserved_bytes as u64,
            committed_physical_bytes: stats.committed_bytes as u64,
            peak_committed_bytes: stats.peak_committed_bytes as u64,
            denied_total: 0,
        })
    }

    fn after_turn(&mut self) -> bool {
        if !std::mem::take(&mut self.pending_checkpoint) {
            return false;
        }
        self.capture_l1();
        let Some(v2) = self.v2.as_mut() else {
            return false;
        };
        if self.loaded.tokens.is_empty() {
            return false;
        }
        let include_mtp = self.loaded.opts.use_mtp;
        let fp8 = self.loaded.opts.fp8_trunk;
        let cfg = self.loaded.cfg.clone();
        let tokens = self.loaded.tokens.clone();
        let identity = v2.identity.clone();
        let Ok(bridge) = CudaEngineStateBridge::new(&mut self.loaded.engine, &cfg, fp8, include_mtp)
        else {
            return false;
        };
        let Ok(adapter) = NemoChonkHybridAdapter::new(
            bridge,
            &cfg,
            &identity,
            tokens,
            v2.meta.clone(),
        ) else {
            return false;
        };
        let spilled = v2
            .store
            .lock()
            .ok()
            .and_then(|mut store| store.enqueue_lru_spill(&adapter).ok())
            .unwrap_or(false);
        v2.meta = adapter.into_page_meta();
        spilled
    }

    fn multimodal_rejection(&self) -> Option<&'static str> {
        Some(TEXT_ONLY_REJECT)
    }

    fn uses_ordered_chat(&self) -> bool {
        true
    }

    fn count_wire_tokens(
        &mut self,
        params: &GenerateParams,
        wire: Option<&WireChat>,
    ) -> Result<usize, String> {
        self.request_tokens(params, wire).map(|ids| ids.len())
    }

    fn count_tokens(&mut self, params: &GenerateParams) -> Result<usize, String> {
        self.count_wire_tokens(params, None)
    }

    fn validate_response_format(format: &ResponseFormat) -> Result<(), String>
    where
        Self: Sized,
    {
        match format {
            ResponseFormat::Text | ResponseFormat::JsonObject | ResponseFormat::JsonSchema(_) => Ok(()),
        }
    }

    fn generate_wire_stream(
        &mut self,
        params: &GenerateParams,
        wire: Option<&WireChat>,
        on_event: &mut dyn FnMut(StreamEvent) -> bool,
    ) -> Result<GenerateStats, String> {
        self.run_wire(params, wire, on_event)
    }

    fn generate_stream(
        &mut self,
        params: &GenerateParams,
        on_event: &mut dyn FnMut(StreamEvent) -> bool,
    ) -> Result<GenerateStats, String> {
        self.run_wire(params, None, on_event)
    }

    fn save_checkpoint(
        &mut self,
        req: &SaveCheckpointRequest,
    ) -> Result<SaveCheckpointResponse, CheckpointError> {
        let Some(v2) = self.v2.as_mut() else {
            return Err(CheckpointError::Unsupported);
        };
        if let Some(tag) = &req.tag {
            validate_checkpoint_tag(tag)?;
        }
        if self.loaded.tokens.is_empty() {
            return Err(CheckpointError::NotFound("no committed conversation".into()));
        }
        let include_mtp = self.loaded.opts.use_mtp;
        let fp8 = self.loaded.opts.fp8_trunk;
        let cfg = self.loaded.cfg.clone();
        let tokens = self.loaded.tokens.clone();
        let identity = v2.identity.clone();
        let bridge = CudaEngineStateBridge::new(&mut self.loaded.engine, &cfg, fp8, include_mtp)
            .map_err(CheckpointError::Io)?;
        let mut adapter = NemoChonkHybridAdapter::new(bridge, &cfg, &identity, tokens, v2.meta.clone())
            .map_err(CheckpointError::Io)?;
        let mut store = v2
            .store
            .lock()
            .map_err(|_| CheckpointError::Busy("checkpoint store unavailable".into()))?;
        let report = store
            .save_pinned(&mut adapter, None, req.tag.as_deref(), model_tier(req.tier))
            .map_err(checkpoint_error)?;
        v2.meta = adapter.into_page_meta();
        Ok(SaveCheckpointResponse {
            checkpoint: checkpoint_summary(&store, &v2.dir, report.ckpt_id, req.tag.clone())?,
            written_bytes: report.bytes_written,
        })
    }

    fn restore_checkpoint(
        &mut self,
        req: &RestoreCheckpointRequest,
    ) -> Result<RestoreCheckpointResponse, CheckpointError> {
        let Some(v2) = self.v2.as_mut() else {
            return Err(CheckpointError::Unsupported);
        };
        let sel = selector(&req.selector)?;
        let include_mtp = self.loaded.opts.use_mtp;
        let fp8 = self.loaded.opts.fp8_trunk;
        let cfg = self.loaded.cfg.clone();
        let identity = v2.identity.clone();
        let tokens = self.loaded.tokens.clone();
        let bridge = CudaEngineStateBridge::new(&mut self.loaded.engine, &cfg, fp8, include_mtp)
            .map_err(CheckpointError::Io)?;
        let mut adapter = NemoChonkHybridAdapter::new(bridge, &cfg, &identity, tokens, v2.meta.clone())
            .map_err(CheckpointError::Io)?;
        let mut store = v2
            .store
            .lock()
            .map_err(|_| CheckpointError::Busy("checkpoint store unavailable".into()))?;
        let allow_fallback = req.allow_context_fallback
            || req.min_tier != CheckpointTierDto::BitwiseContinuation;
        let requested = model_tier(req.min_tier);
        let report = match store.restore_by_selector(sel, &mut adapter, requested, allow_fallback) {
            Ok(report) => report,
            Err(_) if allow_fallback && requested != GuaranteeTier::ContextOnly => {
                drop(store);
                v2.meta = adapter.into_page_meta();
                let tokens = self.loaded.tokens.clone();
                let bridge =
                    CudaEngineStateBridge::new(&mut self.loaded.engine, &cfg, fp8, include_mtp)
                        .map_err(CheckpointError::Io)?;
                adapter = NemoChonkHybridAdapter::new(
                    bridge,
                    &cfg,
                    &identity,
                    tokens,
                    v2.meta.clone(),
                )
                .map_err(CheckpointError::Io)?;
                store = v2
                    .store
                    .lock()
                    .map_err(|_| CheckpointError::Busy("checkpoint store unavailable".into()))?;
                store
                    .restore_by_selector(
                        selector(&req.selector)?,
                        &mut adapter,
                        GuaranteeTier::ContextOnly,
                        true,
                    )
                    .map_err(checkpoint_error)?
            }
            Err(err) => return Err(checkpoint_error(err)),
        };
        drop(store);
        v2.meta = adapter.into_page_meta();
        let committed = report.committed_tokens.clone();
        // Wave 3A: replace this reprefill with engine.adopt_restored(committed).
        self.loaded
            .reset()
            .and_then(|_| self.loaded.prefill_from(&committed, 0))
            .map_err(CheckpointError::Io)?;
        Ok(RestoreCheckpointResponse {
            id: report.ckpt_id.0,
            tier: CheckpointTierDto::ContextOnly,
            restored_tokens: 0,
            reprefill_tokens: committed.len() as u32,
        })
    }

    fn list_checkpoints(&self) -> Result<Vec<CheckpointSummaryDto>, CheckpointError> {
        let Some(v2) = self.v2.as_ref() else {
            return Err(CheckpointError::Unsupported);
        };
        let store = v2
            .store
            .lock()
            .map_err(|_| CheckpointError::Busy("checkpoint store unavailable".into()))?;
        let pins = store.list_checkpoints().map_err(checkpoint_error)?;
        let status = inspect_v2_store(&v2.dir).map_err(CheckpointError::Io)?;
        pins.into_iter()
            .map(|pin| {
                let tag = status
                    .checkpoints
                    .iter()
                    .find(|c| c.ckpt_id == pin.ckpt_id)
                    .and_then(|c| c.tags.first())
                    .cloned();
                checkpoint_summary(&store, &v2.dir, CkptId(pin.ckpt_id), tag)
            })
            .collect()
    }

    fn verify_checkpoint(
        &self,
        sel: &CheckpointSelectorDto,
    ) -> Result<VerifyCheckpointResponse, CheckpointError> {
        let Some(v2) = self.v2.as_ref() else {
            return Err(CheckpointError::Unsupported);
        };
        let store = v2
            .store
            .lock()
            .map_err(|_| CheckpointError::Busy("checkpoint store unavailable".into()))?;
        let report = store.verify(selector(sel)?).map_err(checkpoint_error)?;
        let summary = checkpoint_summary(&store, &v2.dir, report.ckpt_id, None)?;
        Ok(VerifyCheckpointResponse {
            id: summary.id,
            valid: report.mutable_state_ok,
            pages_checked: report.verified_pages as u32,
            bytes_checked: summary.stored_bytes,
            error: None,
        })
    }

    fn unpin_checkpoint(&mut self, sel: &CheckpointSelectorDto) -> Result<(), CheckpointError> {
        let Some(v2) = self.v2.as_mut() else {
            return Err(CheckpointError::Unsupported);
        };
        let mut store = v2
            .store
            .lock()
            .map_err(|_| CheckpointError::Busy("checkpoint store unavailable".into()))?;
        let id = match selector(sel)? {
            bare_model::prefix_cache::ssd_cache::v2_store::V2Selector::Id(id) => id,
            bare_model::prefix_cache::ssd_cache::v2_store::V2Selector::Tag(tag) => store
                .resolve_tag(tag)
                .map_err(checkpoint_error)?
                .ok_or_else(|| CheckpointError::NotFound(tag.into()))?,
        };
        store.unpin_checkpoint(id).map_err(checkpoint_error)
    }
}

pub fn serve_nemochonk(
    dir: &Path,
    model_id: String,
    opts: &NemoChonkCliOptions,
    bind_addr: &str,
    mut config: ServeConfig,
) -> Result<(), String> {
    apply_serve_sampling_defaults(&mut config.sampling_defaults);
    let backend = NemoChonkBackend::load(dir, model_id, opts)?;
    if config.on_listening.is_none() {
        println!(
            "bare serve listening on http://{bind_addr} (nemochonk, max_seq_len={}, auth={})",
            backend.capacity(),
            config.api_key.is_some()
        );
    }
    serve_http_with_config(bind_addr, backend, config)
}

pub fn chat_nemochonk(
    dir: &Path,
    model_id: String,
    opts: &NemoChonkCliOptions,
) -> Result<(NemoChonkBackend, usize), String> {
    let backend = NemoChonkBackend::load(dir, model_id, opts)?;
    let max_seq_len = backend.capacity();
    Ok((backend, max_seq_len))
}

fn sha256(data: &[u8]) -> [u8; 32] {
    const K: [u32; 64] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4,
        0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe,
        0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f,
        0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7,
        0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc,
        0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b,
        0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116,
        0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7,
        0xc67178f2,
    ];
    let mut h: [u32; 8] = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
        0x5be0cd19,
    ];
    let bit_len = (data.len() as u64).saturating_mul(8);
    let mut buf = data.to_vec();
    buf.push(0x80);
    while buf.len() % 64 != 56 {
        buf.push(0);
    }
    buf.extend_from_slice(&bit_len.to_be_bytes());
    for chunk in buf.as_chunks::<64>().0 {
        let mut w = [0u32; 64];
        for i in 0..16 {
            w[i] = u32::from_be_bytes(chunk[i * 4..i * 4 + 4].try_into().unwrap());
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }
        let mut a = h[0];
        let mut b = h[1];
        let mut c = h[2];
        let mut d = h[3];
        let mut e = h[4];
        let mut f = h[5];
        let mut g = h[6];
        let mut hh = h[7];
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let t1 = hh
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let t2 = s0.wrapping_add(maj);
            hh = g;
            g = f;
            f = e;
            e = d.wrapping_add(t1);
            d = c;
            c = b;
            b = a;
            a = t1.wrapping_add(t2);
        }
        h[0] = h[0].wrapping_add(a);
        h[1] = h[1].wrapping_add(b);
        h[2] = h[2].wrapping_add(c);
        h[3] = h[3].wrapping_add(d);
        h[4] = h[4].wrapping_add(e);
        h[5] = h[5].wrapping_add(f);
        h[6] = h[6].wrapping_add(g);
        h[7] = h[7].wrapping_add(hh);
    }
    let mut out = [0u8; 32];
    for (i, word) in h.iter().enumerate() {
        out[i * 4..i * 4 + 4].copy_from_slice(&word.to_be_bytes());
    }
    out
}

fn hex_encode(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0xf) as usize] as char);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use bare_server::GenerateParams;
    use serde_json::json;

    #[test]
    fn openai_messages_tools_and_effort_convert() {
        let messages = vec![
            json!({"role": "system", "content": "be brief"}),
            json!({"role": "user", "content": "weather?"}),
            json!({
                "role": "assistant",
                "content": "",
                "reasoning": "need a tool",
                "tool_calls": [{
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "lookup", "arguments": "{\"city\":\"Paris\"}"}
                }]
            }),
            json!({"role": "tool", "tool_call_id": "call_1", "content": "sunny"}),
        ];
        let chat = chat_messages_from_wire(&messages).unwrap();
        assert_eq!(chat[0], NemoChonkChatMessage::System("be brief".into()));
        assert_eq!(chat[1], NemoChonkChatMessage::User("weather?".into()));
        match &chat[2] {
            NemoChonkChatMessage::Assistant {
                reasoning,
                tool_calls,
                ..
            } => {
                assert_eq!(reasoning.as_deref(), Some("need a tool"));
                assert_eq!(tool_calls[0].name, "lookup");
                assert_eq!(tool_calls[0].arguments["city"], "Paris");
            }
            other => panic!("expected assistant, got {other:?}"),
        }
        match &chat[3] {
            NemoChonkChatMessage::Tool { content, call_id } => {
                assert_eq!(content, "sunny");
                assert_eq!(call_id.as_deref(), Some("call_1"));
            }
            other => panic!("expected tool, got {other:?}"),
        }
        let params = GenerateParams {
            reasoning_effort: 0.9,
            ..GenerateParams::default()
        };
        assert_eq!(params.nemochonk_reasoning_effort(), "max");
        let params = GenerateParams {
            reasoning_effort: 0.7,
            ..GenerateParams::default()
        };
        assert_eq!(effort_from_params(&params), NemoChonkReasoningEffort::High);
        let opts = NemoChonkChatOptions {
            reasoning_effort: parse_reasoning_effort(Some("high")).unwrap(),
            tools: Some(vec![json!({"type": "function", "function": {"name": "lookup"}})]),
            json_schema: Some(json!({"type": "object"})),
            add_generation_prompt: true,
        };
        assert_eq!(opts.reasoning_effort, NemoChonkReasoningEffort::High);
        assert_eq!(opts.tools.as_ref().unwrap()[0]["function"]["name"], "lookup");
        assert_eq!(chat_effort(0.0, false), 0.7);
        assert_eq!(chat_effort(0.9, true), 0.7);
        assert_eq!(chat_effort(0.99, true), 0.99);
    }

    #[test]
    fn rejects_multimodal_image_blocks() {
        let messages = vec![json!({
            "role": "user",
            "content": [
                {"type": "text", "text": "see"},
                {"type": "image_url", "image_url": {"url": "https://example.invalid/x.png"}}
            ]
        })];
        let err = chat_messages_from_wire(&messages).unwrap_err();
        assert!(err.contains("text-only"), "{err}");
        let params = GenerateParams {
            image_urls: vec!["file.png".into()],
            ..GenerateParams::default()
        };
        assert!(!params.image_urls.is_empty());
        assert!(TEXT_ONLY_REJECT.contains("text-only"));
    }

    #[test]
    fn output_hash_is_deterministic() {
        let a = output_hash(&[1, 2, 3, 4]);
        let b = output_hash(&[1, 2, 3, 4]);
        let c = output_hash(&[1, 2, 3, 5]);
        assert_eq!(a, b);
        assert_ne!(a, c);
        assert_eq!(a.len(), 64);
        assert_eq!(output_hash(&[]), output_hash(&[]));
        // SHA-256("") 
        assert_eq!(
            output_hash(&[]),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
    }

    #[test]
    fn sampling_conversion_preserves_min_p() {
        let params = GenerateParams {
            temperature: 1.0,
            top_p: 1.0,
            top_k: 20,
            min_p: 0.005,
            presence_penalty: 0.1,
            repetition_penalty: 1.05,
            seed: Some(7),
            stop: vec!["END".into()],
            ..GenerateParams::default()
        };
        let sampling = sampling_from_params(&params);
        assert_eq!(sampling.min_p, 0.005);
        assert_eq!(sampling.temperature, 1.0);
        assert_eq!(sampling.top_k, 20);
        assert_eq!(sampling.seed, Some(7));
        assert_eq!(sampling.stop, vec!["END".to_string()]);
        assert!(!sampling.is_greedy());
        let greedy = SamplingParams {
            temperature: 0.0,
            min_p: 0.005,
            ..SamplingParams::default()
        };
        assert!(greedy.is_greedy());
    }

    #[test]
    fn stream_parser_maps_reasoning_content_and_tools() {
        let mut parser = NemoChonkStreamParser::new();
        let mut events = parser.push("[THINK]plan[/THINK]hello");
        events.extend(parser.push("[TOOL_CALLS]lookup[ARGS]{\"city\":\"Paris\"}"));
        events.extend(parser.finish());
        let mut index = 0usize;
        let mapped: Vec<StreamEvent> = events
            .into_iter()
            .map(|event| map_stream_event(event, &mut index))
            .collect();
        assert!(mapped.iter().any(|e| matches!(e, StreamEvent::Reasoning(t) if t.contains("plan"))));
        assert!(mapped.iter().any(|e| matches!(e, StreamEvent::Content(t) if t.contains("hello"))));
        assert!(mapped.iter().any(|e| matches!(
            e,
            StreamEvent::ToolCall { name, arguments, .. }
                if name == "lookup" && arguments.contains("Paris")
        )));
    }
}
