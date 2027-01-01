//! CLI and server routes for the official Muse Glimmer 1.5 ModelOpt checkpoint.
use std::{
    collections::VecDeque,
    fs::File,
    io::{BufRead, BufReader},
    path::{Path, PathBuf},
    sync::{atomic::AtomicUsize, Arc, Mutex, OnceLock},
    time::Instant,
};

use super::qwen35_cli::{bench_engine, BenchOptions, StopText};
use super::workspace_index::{self, CodrafterFlags};
use super::xray_tap::Tracer;
use bare_cuda::{CudaContext, CudaDevice, DeviceBuffer};
use bare_model::{
    codrafter::WorkspaceSuffixIndex,
    model_engine::{generate_guided_stream, TokenGuide},
    muse_glimmer::{
        cache::{LanePlan, MuseCacheIdentity, MusePrefixCache, PromptBoundary},
        guide::MuseGuide,
        protocol::{
            declared_tool_names, render_chat_json, MuseStreamEvent, MuseStreamParser, MuseToolChoice, START_ID,
        },
        vision::{data_uri, expand_images, MuseGlimmerImageProcessor, MuseGlimmerVisionEncoder, Patches},
        v2_adapter::MUSE_V2_PAGE_TOKENS,
        MuseAdapter, VisualRows,
    },
    prefix_cache::{
        ssd_cache::{format::SamplerWire, page_state::PageMetaTable, SsdCacheConfig},
        PrefixPick,
    },
    startup::{self, Event, Step},
    structured::{Schema, TokenVocabulary},
    xray::Tap,
    BareModelEngine, BareTokenizer, ExecMode, GenOutput, MuseGlimmerBinding, MuseGlimmerConfig, MuseGlimmerEngine,
    SamplingParams, MUSE_FAST_OPS,
};
use bare_runtime::mem_guard::{MemoryGuard, MemoryGuardConfig, GIB};
use bare_server::checkpoints::{
    validate_checkpoint_tag, CheckpointError, CheckpointSelectorDto, CheckpointSummaryDto, CheckpointTierDto, RestoreCheckpointRequest,
    RestoreCheckpointResponse, SaveCheckpointRequest, SaveCheckpointResponse, VerifyCheckpointResponse,
};
use bare_server::{
    GenerateParams, GenerateStats, InferenceBackend, RequestValidator, ResponseFormat, StreamEvent, WireChat,
};
use serde_json::{json, Value};

mod multilane;
pub(super) use multilane::MultiLaneBackend;
use v2::V2Cache;

const DEFAULT_CONTEXT: usize = 32768;
pub(super) const DEFAULT_EFFORT: f32 = 0.99;
const DEFAULT_PREFILL_CHUNK: usize = 512;
const MIN_PREFILL_CHUNK: usize = 32;
const MAX_PREFILL_CHUNK: usize = 4096;

/// Tokens between progress and cancellation checks. Only the last chunk
/// runs the output head, regardless of the chunk size.
pub(super) fn clamp_prefill_chunk(n: usize) -> usize {
    n.clamp(MIN_PREFILL_CHUNK, MAX_PREFILL_CHUNK)
}

/// The chunk size that `BARE_MUSE_PREFILL_CHUNK` asks for.
pub(super) fn env_prefill_chunk() -> Option<usize> {
    parse_prefill_chunk(&std::env::var("BARE_MUSE_PREFILL_CHUNK").ok()?)
}

fn parse_prefill_chunk(value: &str) -> Option<usize> {
    value.trim().parse().ok().map(clamp_prefill_chunk)
}

pub(super) fn prefill_chunk_size(mode: ExecMode) -> usize {
    env_prefill_chunk().unwrap_or(match mode {
        ExecMode::Exact => DEFAULT_PREFILL_CHUNK,
        ExecMode::Fast => 1024,
    })
}

/// Resolve `--drafter dflash2` to a concrete assistant checkpoint. The
/// resolution order is: explicit path, `BARE_MUSE_GLIMMER_ASSISTANT` /
/// `MUSE_GLIMMER_ASSISTANT`, sibling of the target (`<parent>/-assistant` or
/// `<target>-assistant`), then the local HF cache. No network access happens
/// here; a cached snapshot is used only when it is already complete.
pub(super) fn assistant(
    choice: &super::DrafterChoice,
    steps: usize,
    target: &Path,
) -> Option<(PathBuf, usize)> {
    let path = match choice {
        super::DrafterChoice::Dflash2(Some(path)) => Some(path.clone()),
        super::DrafterChoice::Dflash2(None) => super::model_cache::muse_assistant_dir(target),
        _ => None,
    }?;
    if path != target {
        startup::diagnostic(
            || format!("Muse Glimmer DFlash-2 assistant: {}", path.display()),
            |_| format!("assistant={}", path.display()),
        );
    }
    Some((path, steps))
}

/// Settings of the Muse Glimmer engine and its prefix cache, shared by every command.
#[derive(Clone, Debug)]
pub(super) struct MuseOptions {
    pub(super) adapter: Option<PathBuf>,
    pub(super) codrafter: CodrafterFlags,
    /// `--codrafter`. The other co-drafter flags also turn it on.
    pub(super) use_codrafter: bool,
    /// Rows per FAST verification tile. `None` follows the KV format.
    pub(super) verify_width: Option<usize>,
    pub(super) context: Option<usize>,
    pub(super) mem_cfg: MemoryGuardConfig,
    pub(super) exec_mode: ExecMode,
    pub(super) prefix_slots: Option<usize>,
    pub(super) ssd_cache: Option<SsdCacheConfig>,
    pub(super) shortlist_len: Option<usize>,
    pub(super) no_shortlist: bool,
    pub(super) nvfp4_kv: bool,
    pub(super) show_thinking: bool,
    pub(super) prefill_chunk: usize,
    /// The user chose `prefill_chunk`, so nothing may change it.
    pub(super) prefill_chunk_explicit: bool,
}

impl Default for MuseOptions {
    fn default() -> Self {
        Self {
            adapter: None,
            codrafter: CodrafterFlags::default(),
            use_codrafter: false,
            verify_width: None,
            context: None,
            mem_cfg: MemoryGuardConfig::default(),
            exec_mode: ExecMode::Exact,
            prefix_slots: None,
            ssd_cache: None,
            shortlist_len: None,
            no_shortlist: false,
            nvfp4_kv: false,
            show_thinking: false,
            prefill_chunk: prefill_chunk_size(ExecMode::Exact),
            prefill_chunk_explicit: env_prefill_chunk().is_some(),
        }
    }
}

impl MuseOptions {
    /// Draft head rows to restrict proposals to. `None`, the default, scores the full head.
    fn shortlist_rows(&self) -> Option<usize> {
        self.shortlist_len.filter(|_| !self.no_shortlist)
    }

    /// Flags routed only through `EngineOptions` (chat/serve); `run`/`bench`
    /// parse the same flags in `main.rs` and build this struct explicitly.
    pub(super) fn parse_flag(&mut self, args: &[String], i: &mut usize) -> Result<bool, String> {
        match args[*i].as_str() {
            "--nvfp4-kv" => self.nvfp4_kv = true,
            "--show-thinking" => self.show_thinking = true,
            _ => {
                return Ok(self.codrafter.parse_flag(args, i)?
                    || parse_codrafter(&mut self.use_codrafter, &args[*i])
                    || parse_verify_width(&mut self.verify_width, args, i)?
                    || super::parse_adapter(&mut self.adapter, args, i)?)
            }
        }
        Ok(true)
    }

    /// Options of `chat` and `serve`.
    fn for_engine(opts: &super::EngineOptions) -> Result<Self, String> {
        let mut options = opts.muse.clone();
        options.context = opts.max_seq_len;
        options.mem_cfg = opts.mem_cfg.clone();
        options.exec_mode = opts.exec_mode;
        options.prefill_chunk = prefill_chunk_size(opts.exec_mode);
        options.prefill_chunk_explicit = env_prefill_chunk().is_some();
        options.ssd_cache = opts.ssd_config()?.or_else(SsdCacheConfig::from_env);
        options.shortlist_len = opts.shortlist_len;
        options.no_shortlist = opts.no_shortlist;
        Ok(options)
    }

    /// Reject unsupported combinations before any CUDA allocation.
    pub(super) fn validate(&self) -> Result<(), String> {
        if self.prefix_slots == Some(0) {
            return Err("Muse Glimmer needs at least one resident prefix (--prefix-slots auto|1..)".into());
        }
        if !(MIN_PREFILL_CHUNK..=MAX_PREFILL_CHUNK).contains(&self.prefill_chunk) {
            return Err(format!(
                "Muse Glimmer prefill chunk must be {MIN_PREFILL_CHUNK}..={MAX_PREFILL_CHUNK}"
            ));
        }
        if self.codrafter.disabled && self.use_codrafter {
            return Err("--no-codrafter cannot be combined with --codrafter".into());
        }
        self.codrafter.validate()
    }

    /// Whether to draft on the CPU, given whether there are files to quote. Off by default.
    fn codrafts(&self, workspace: bool) -> bool {
        !self.codrafter.disabled && (self.use_codrafter || self.codrafter.calib || workspace)
    }

    /// Value of the `X-Bare-Execution` HTTP header / bench `execution` object.
    fn execution_label(&self, adapter_id: Option<[u8; 32]>) -> String {
        let ops = reordered_ops(self.exec_mode);
        let ops = if ops.is_empty() { "none".to_owned() } else { ops.join(",") };
        let mut label = format!(
            "mode={}; dense=nvfp4; reordered-ops={ops}",
            self.exec_mode.as_str()
        );
        if let Some(id) = adapter_id {
            use std::fmt::Write;
            label.push_str("; adapter=");
            for byte in &id[..6] {
                write!(label, "{byte:02x}").unwrap();
            }
        }
        label
    }
}

fn reordered_ops(mode: ExecMode) -> &'static [&'static str] {
    match mode {
        ExecMode::Exact => &[],
        ExecMode::Fast => MUSE_FAST_OPS,
    }
}

/// Parse `--codrafter`.
pub(super) fn parse_codrafter(on: &mut bool, arg: &str) -> bool {
    let found = arg == "--codrafter";
    *on |= found;
    found
}

/// Reject `--codrafter` for models without a co-drafter.
pub(super) fn check_codrafter(on: bool, kind: super::ModelKind) -> Result<(), String> {
    if on && kind != super::ModelKind::MuseGlimmer {
        return Err("--codrafter requires Muse Glimmer".into());
    }
    Ok(())
}

const VERIFY_WIDTH_ENV: &str = "BARE_MUSE_VERIFY_WIDTH";

fn verify_width(value: &str, source: &str) -> Result<usize, String> {
    match value.trim().parse() {
        Ok(width @ (16 | 32 | 48 | 64)) => Ok(width),
        _ => Err(format!("{source} must be 16, 32, 48 or 64, got {value:?}")),
    }
}

/// Parse `--verify-width`.
pub(super) fn parse_verify_width(
    width: &mut Option<usize>,
    args: &[String],
    i: &mut usize,
) -> Result<bool, String> {
    const FLAG: &str = "--verify-width";
    if args[*i] != FLAG {
        return Ok(false);
    }
    *i += 1;
    *width = Some(verify_width(args.get(*i).map_or("", String::as_str), FLAG)?);
    Ok(true)
}

/// Reject `--verify-width` for models that have no such tile.
pub(super) fn check_verify_width(width: Option<usize>, kind: super::ModelKind) -> Result<(), String> {
    if width.is_some() && kind != super::ModelKind::MuseGlimmer {
        return Err("--verify-width requires Muse Glimmer".into());
    }
    Ok(())
}

/// The flag, else the environment.
fn resolve_verify_width(flag: Option<usize>, env: Option<&str>) -> Result<Option<usize>, String> {
    match (flag, env.filter(|v| !v.trim().is_empty())) {
        (None, Some(value)) => verify_width(value, VERIFY_WIDTH_ENV).map(Some),
        _ => Ok(flag),
    }
}

/// Reject flags that Muse Glimmer has no use for before any CUDA allocation.
pub(super) fn check_flags(args: &[String], use_spec: bool) -> Result<(), String> {
    // Keep the shared `--system` / `--draft-steps` contract in one place.
    let mut shared = super::qwen35_cli::TargetOnlyFlags::default();
    for flag in args {
        if flag == "--system" || flag == "--draft-steps" {
            shared.observe(flag);
        }
    }
    const UNSUPPORTED: &[&str] = &[
        "--fp8-dense",
        "--exact-prefill",
        "--lora",
        "--default-lora",
        "--lora-scale",
        "--lora-merge",
        "--verify-baseline",
    ];
    if let Some(flag) = args.iter().find(|a| UNSUPPORTED.contains(&a.as_str())) {
        return Err(format!("Muse Glimmer does not support {flag}"));
    }
    if args.iter().any(|a| a == "--draft-steps") && !use_spec {
        return Err("Muse Glimmer --draft-steps requires --drafter dflash2".into());
    }
    shared.check_muse(use_spec)?;
    Ok(())
}

pub(super) fn effort_name(value: f32) -> Result<&'static str, String> {
    match value {
        0.2 => Ok("low"),
        0.7 => Ok("medium"),
        0.9 => Ok("high"),
        0.99 => Ok("xhigh"),
        _ => Err("Muse Glimmer requires reasoning effort low, medium, high or xhigh".into()),
    }
}

fn tokenizer(dir: &Path) -> Result<BareTokenizer, String> {
    let tok = BareTokenizer::from_dir(dir)?;
    tok.byte_level_decoder()?;
    if tok.contiguous_vocab_size(202048)? != 202048 {
        return Err("Muse Glimmer requires all 202048 tokenizer IDs".into());
    }
    for (marker, id) in [
        ("<|begin_of_text|>", 200000),
        ("<|end_of_text|>", 200001),
        ("<|eom|>", 200007),
        ("<|eot|>", 200008),
        ("<|start|>", 200022),
        ("<|message|>", 200023),
    ] {
        if tok.encode(marker, false)? != [id] {
            return Err(format!(
                "invalid Muse Glimmer tokenizer: expected {marker} at {id}"
            ));
        }
    }
    Ok(tok)
}

/// Size an assistant checkpoint from its safetensors index (or its single
/// shard), without mmap-ing the 1.8 GiB payload.
fn assistant_bytes(dir: &Path) -> Result<u64, String> {
    let index = dir.join("model.safetensors.index.json");
    let shards: Vec<String> = if index.is_file() {
        let v: serde_json::Value = serde_json::from_str(
            &std::fs::read_to_string(&index).map_err(|e| format!("{}: {e}", index.display()))?,
        )
        .map_err(|e| format!("{}: {e}", index.display()))?;
        let mut names: Vec<String> = v
            .get("weight_map")
            .and_then(|m| m.as_object())
            .ok_or("assistant index has no weight_map")?
            .values()
            .filter_map(|f| f.as_str())
            .map(str::to_owned)
            .collect();
        names.sort();
        names.dedup();
        names
    } else {
        vec!["model.safetensors".into()]
    };
    let mut total = 0u64;
    for name in shards {
        let path = dir.join(&name);
        total = total
            .checked_add(
                std::fs::metadata(&path)
                    .map_err(|e| format!("{}: {e}", path.display()))?
                    .len(),
            )
            .ok_or("assistant size overflow")?;
    }
    Ok(total)
}

fn adapter_summary(adapter: &MuseAdapter) -> startup::Projection {
    startup::Projection {
        short_id: adapter.short_id(),
        device_bytes: adapter.arena_bytes(),
    }
}

pub(super) fn inspect(
    dir: &Path,
    context: Option<usize>,
    mem: MemoryGuardConfig,
    choice: &super::DrafterChoice,
    steps: usize,
    mode: ExecMode,
    adapter: Option<&Path>,
) -> Result<(), String> {
    let adapter = adapter.map(MuseAdapter::open).transpose()?;
    let cfg = MuseGlimmerConfig::from_dir(dir)?;
    let context = context.unwrap_or(DEFAULT_CONTEXT);
    let bytes = cfg
        .arena_bytes(context)?
        .checked_add(adapter.as_ref().map_or(0, MuseAdapter::arena_bytes))
        .ok_or("Muse Glimmer arena overflow")? as u64;
    let st = cfg.open_weights(dir)?;
    let binding = MuseGlimmerBinding::bind(&cfg, &st)?;
    tokenizer(dir)?;
    let draft = assistant(choice, steps, dir);
    let weights = draft
        .as_ref()
        .map(|(path, _)| assistant_bytes(path))
        .transpose()?
        .unwrap_or(0);
    let budget = MemoryGuard::new(mem)
        .compute_budget(bytes + weights)
        .map_err(|e| e.to_string())?;
    println!("Muse Glimmer 1.5 30B (muse_glimmer)\nLayers: {} · Text shards: {}\nAttention: W4A16_NVFP4 · MLP: NVFP4 · KV: BF16\nContext: {context} (model limit {})\nArena: {:.3} GiB · Memory ceiling: {:.3} GiB · Mode: {}",
        binding.layers.len(),MuseGlimmerConfig::text_shards(dir)?.len(),cfg.max_position_embeddings,bytes as f64/GIB as f64,budget.hard_ceiling_bytes as f64/GIB as f64,mode.as_str());
    if let Some(adapter) = &adapter {
        println!("{}", adapter_summary(adapter));
    }
    if let Some((path, steps)) = &draft {
        println!("DFlash-2 assistant : {} ({:.3} GiB, K={})", path.display(), weights as f64 / GIB as f64, if *steps == 0 { "adaptive" } else { "linear" });
        println!("Total weights      : {:.3} GiB (target arena + assistant)", (bytes + weights) as f64 / GIB as f64);
    } else if matches!(choice, super::DrafterChoice::Dflash2(_)) {
        println!("DFlash-2 assistant : not found (set BARE_MUSE_GLIMMER_ASSISTANT or place <target>-assistant beside the target)");
    }
    Ok(())
}

pub(super) fn prompt(
    text: String,
    chat: bool,
    system: Option<String>,
    effort: Option<f32>,
    max_tokens: usize,
) -> GenerateParams {
    let mut messages = vec![];
    if let Some(system) = system {
        messages.push(json!({"role":"system","content":system}));
    }
    if chat {
        messages.push(json!({"role":"user","content":text}));
    }
    GenerateParams {
        prompt: text,
        messages,
        is_chat: chat,
        reasoning_effort: effort.unwrap_or(DEFAULT_EFFORT),
        max_tokens,
        ..Default::default()
    }
}

/// `--json-schema` takes a file or an inline schema.
pub(super) fn schema_format(spec: &str) -> Result<ResponseFormat, String> {
    let text = if spec.trim_start().starts_with('{') {
        spec.to_owned()
    } else {
        std::fs::read_to_string(spec).map_err(|e| format!("{spec}: {e}"))?
    };
    serde_json::from_str(&text).map(ResponseFormat::JsonSchema).map_err(|e| format!("--json-schema: {e}"))
}

/// Download `--image <url>`. Servers never fetch URLs on behalf of a client.
pub(super) fn fetch_image(src: String) -> Result<String, String> {
    if !is_remote(&src) {
        return Ok(src);
    }
    let out = std::process::Command::new("curl")
        .args(["-fsSL", "--proto", "=http,https", "--max-time", "60", "--max-filesize", "67108864", "--", &src])
        .output()
        .map_err(|e| format!("curl: {e}"))?;
    if !out.status.success() {
        return Err(format!("{src}: {}", String::from_utf8_lossy(&out.stderr).trim()));
    }
    Ok(data_uri(&out.stdout))
}

fn is_remote(src: &str) -> bool {
    src.starts_with("http://") || src.starts_with("https://")
}

fn load_image(src: &str) -> Result<Patches, String> {
    if is_remote(src) {
        return Err("remote image URLs are not fetched; send the image as a base64 data URI".into());
    }
    MuseGlimmerImageProcessor::from_source(src)
}

/// Images decoded while a request was validated, until its generation takes them.
#[derive(Clone, Default)]
struct DecodedImages(Arc<Mutex<Vec<(String, Patches)>>>);

impl DecodedImages {
    const KEEP: usize = 8;

    fn put(&self, sources: &[String], images: Vec<(usize, Patches)>) {
        let mut kept = self.0.lock().unwrap_or_else(|e| e.into_inner());
        kept.extend(sources.iter().cloned().zip(images.into_iter().map(|(_, image)| image)));
        let excess = kept.len().saturating_sub(Self::KEEP);
        kept.drain(..excess);
    }

    fn take(&self, src: &str) -> Option<Patches> {
        let mut kept = self.0.lock().unwrap_or_else(|e| e.into_inner());
        let i = kept.iter().position(|(key, _)| key == src)?;
        Some(kept.remove(i).1)
    }
}

/// A tokenized request. Image rows have IDs derived from the image, and `images` gives the
/// position of their first row.
struct Prompt {
    ids: Vec<u32>,
    images: Vec<(usize, Patches)>,
}

/// Server requests may carry efforts between the levels of the template.
fn request_effort(value: f32) -> Result<&'static str, String> {
    match value {
        v if v <= 0. => effort_name(v),
        v if v <= 0.2 => Ok("low"),
        v if v <= 0.7 => Ok("medium"),
        // The server gives Anthropic's largest thinking budget the value 0.8.
        v if v == 0.8 || v >= 0.95 => Ok("xhigh"),
        _ => Ok("high"),
    }
}

/// Tools the model may call, and how it must.
fn request_tools(p: &GenerateParams) -> Result<(&[Value], MuseToolChoice), String> {
    let choice = MuseToolChoice::parse(p.tool_choice.as_ref().unwrap_or(&Value::Null))?;
    let tools = p.tools.as_deref().filter(|_| choice.allows_tools()).unwrap_or_default();
    let names = declared_tool_names(tools);
    let satisfiable = match &choice {
        MuseToolChoice::Required => !tools.is_empty(),
        MuseToolChoice::Named(_) => names.iter().any(|name| choice.allows_name(name)),
        _ => true,
    };
    if names.is_empty() && !tools.is_empty() {
        return Err("tools must declare functions with a name".into());
    }
    if !satisfiable {
        return Err("tool_choice requires a tool that the request does not declare".into());
    }
    Ok((tools, choice))
}

fn request_schema(format: &ResponseFormat) -> Result<Option<Schema>, String> {
    match format {
        ResponseFormat::Text => Ok(None),
        ResponseFormat::JsonObject => Ok(Some(Schema::object())),
        ResponseFormat::JsonSchema(schema) => Schema::compile(schema).map(Some),
    }
}

/// Messages as JSON. `image_urls` that no message mentions join the last user message.
fn messages_json(p: &GenerateParams, wire: Option<&WireChat>) -> Result<String, String> {
    if let Some(wire) = wire {
        return Ok(wire.messages_json.clone());
    }
    let mut messages = p.messages.clone();
    if messages.is_empty() {
        messages.push(json!({"role":"user","content":p.prompt}));
    }
    let is_image = |part: &Value| matches!(part["type"].as_str(), Some("image" | "input_image" | "image_url"));
    let has_image = |m: &Value| m["content"].as_array().is_some_and(|parts| parts.iter().any(is_image));
    if !p.image_urls.is_empty() && !messages.iter().any(has_image) {
        let user = messages.iter_mut().rfind(|m| m["role"] == "user");
        let content = &mut user.ok_or("images require a user message")?["content"];
        let mut parts: Vec<Value> =
            p.image_urls.iter().map(|url| json!({"type":"image_url","image_url":{"url":url}})).collect();
        match content.take() {
            Value::Array(text) => parts.extend(text),
            text => parts.push(json!({"type":"text","text":text})),
        }
        *content = parts.into();
    }
    Ok(Value::Array(messages).to_string())
}

fn request_prompt(
    tok: &BareTokenizer,
    p: &GenerateParams,
    wire: Option<&WireChat>,
    capacity: usize,
    image: &dyn Fn(&str) -> Result<Patches, String>,
) -> Result<Prompt, String> {
    if !p.unsupported_options.is_empty() {
        return Err(format!(
            "unsupported Muse Glimmer options: {}",
            p.unsupported_options.join(", ")
        ));
    }
    let (tools, _) = request_tools(p)?;
    let schema = request_schema(&p.response_format)?;
    let (ids, images) = if p.is_chat {
        let mut options = json!({
            "reasoning_effort": request_effort(p.reasoning_effort)?,
            "current_date": super::bench_cli::utc_date(),
        });
        if let ResponseFormat::JsonSchema(schema) = &p.response_format {
            options["response_format"] = json!({"type":"json_schema","json_schema":{"schema":schema}});
        }
        let mut options = options.to_string();
        if !tools.is_empty() {
            let declared = wire.and_then(|w| w.tools_json.clone());
            let declared = declared.unwrap_or_else(|| json!(tools).to_string());
            options.truncate(options.len() - 1);
            options.push_str(&format!(",\"tools\":{declared}}}"));
        }
        let messages = messages_json(p, wire)?;
        let rendered = render_chat_json(&messages, &options)?;
        let images = p.image_urls.iter().map(|src| image(src)).collect::<Result<Vec<_>, _>>()?;
        let ids = muse_tokenize_with_prefix_cache(tok, &messages, &options, &rendered, images.is_empty())?;
        let (ids, starts) = expand_images(&ids, &images)?;
        (ids, starts.into_iter().zip(images).collect())
    } else if !p.image_urls.is_empty() || !tools.is_empty() || schema.is_some() {
        return Err("images, tools and structured output require a chat prompt".into());
    } else {
        let ids = match &p.prompt_ids {
            Some(ids) => ids.clone(),
            None => tok.encode(&p.prompt, false)?,
        };
        if let Some(id) = ids.iter().find(|&&id| id >= 202048) {
            return Err(format!("invalid Muse Glimmer token {id}"));
        }
        (ids, vec![])
    };
    if ids.is_empty() || ids.len() > capacity {
        return Err(format!(
            "prompt length {} outside 1..={capacity}",
            ids.len()
        ));
    }
    Ok(Prompt { ids, images })
}

/// Index the workspace given by the co-drafter flags or the environment.
fn index_workspace(
    flags: &CodrafterFlags,
    tok: &BareTokenizer,
) -> Result<Option<Arc<WorkspaceSuffixIndex>>, String> {
    let roots = flags.roots()?;
    if roots.is_empty() {
        return Ok(None);
    }
    let (index, stats) = workspace_index::build(&roots, |text| tok.encode(text, false))?;
    startup::diagnostic(
        || {
            format!(
                "Workspace index: {} files, {} tokens, {} entries in {:.0} ms",
                stats.files, stats.tokens, stats.entries, stats.build_ms
            )
        },
        |_| {
            format!(
                "workspace_files={} workspace_tokens={} workspace_entries={} workspace_ms={:.0}",
                stats.files, stats.tokens, stats.entries, stats.build_ms
            )
        },
    );
    Ok(Some(index))
}

pub(super) struct Backend {
    /// Loaded for the first image. Dropped before `engine` releases the primary CUDA context.
    vision: Option<MuseGlimmerVisionEncoder>,
    cache: MusePrefixCache,
    engine: MuseGlimmerEngine,
    tok: Arc<BareTokenizer>,
    dir: PathBuf,
    guard: MemoryGuard,
    model_id: String,
    options: MuseOptions,
    /// Loaded for the first constrained reply.
    vocabulary: Option<Arc<TokenVocabulary>>,
    decoded: DecodedImages,
    /// The last turn is not on SSD yet.
    unsaved: bool,
    /// That turn has reasoning, which the next prompt may leave out.
    reasoned: bool,
    tap: Tap,
    /// The only user of the SSD directory. `cache` keeps to memory.
    v2_store: Option<V2Cache>,
    /// Which pages of `engine` are on SSD.
    v2_page_meta: PageMetaTable,
    /// The tokens that `v2_page_meta` last described.
    v2_held: Vec<u32>,
    /// Continues the conversation in `engine`, unless something else ran since.
    last_sampler: Option<SamplerWire>,
}

impl Drop for Backend {
    fn drop(&mut self) {
        let _ = self.engine.ctx().set_current();
        let _ = self.engine.stream().synchronize();
    }
}

/// Turns decoded tokens into server events.
struct Reply<'a> {
    parser: Option<MuseStreamParser>,
    stops: StopText,
    stop_strings: &'a [String],
    matched: Option<&'a str>,
    /// A message started after some content was sent.
    separate: bool,
    sent: bool,
    reasoning_tokens: usize,
    tool_calls: usize,
}

impl<'a> Reply<'a> {
    /// Returns false to stop generating.
    fn push(&mut self, id: u32, delta: String, event: &mut dyn FnMut(StreamEvent) -> bool) -> bool {
        let Some(parser) = &mut self.parser else {
            return matches!(id, 200001 | 200008) || self.content(delta, event);
        };
        self.separate |= id == START_ID && self.sent;
        let events = parser.push_token(id, &delta);
        if id < 200000 && parser.in_reasoning_body() {
            self.reasoning_tokens += 1;
            if !event(StreamEvent::ReasoningTokens(self.reasoning_tokens)) {
                return false;
            }
        }
        events.into_iter().all(|e| self.emit(e, event))
    }

    fn emit(&mut self, e: MuseStreamEvent, event: &mut dyn FnMut(StreamEvent) -> bool) -> bool {
        match e {
            MuseStreamEvent::Reasoning(text) => event(StreamEvent::Reasoning(text)),
            MuseStreamEvent::Content(text) => {
                let gap = if std::mem::take(&mut self.separate) { "\n\n" } else { "" };
                self.sent = true;
                self.content(format!("{gap}{text}"), event)
            }
            MuseStreamEvent::ToolCall { index, id, name, arguments } => {
                self.tool_calls += 1;
                event(StreamEvent::ToolCall { index, id, name, arguments })
            }
        }
    }

    fn content(&mut self, delta: String, event: &mut dyn FnMut(StreamEvent) -> bool) -> bool {
        let (text, stop) = self.stops.push(delta, self.stop_strings);
        self.matched = stop;
        let connected = text.is_empty() || event(StreamEvent::Content(text));
        connected && self.matched.is_none()
    }

    /// Send what was held back, including a tool call that the token limit cut short after
    /// its last argument. `tail` is an incomplete character.
    fn finish(&mut self, tail: String, event: &mut dyn FnMut(StreamEvent) -> bool) {
        if self.matched.is_some() {
            return;
        }
        let in_content = self.parser.as_ref().is_none_or(MuseStreamParser::in_content_body);
        let mut text = std::mem::take(&mut self.stops.0);
        if in_content {
            text.push_str(&tail);
        }
        if !text.is_empty() && !event(StreamEvent::Content(text)) {
            return;
        }
        let rest = self.parser.as_mut().map(MuseStreamParser::finish).unwrap_or_default();
        rest.into_iter().all(|e| self.emit(e, event));
    }
}

/// `.bssd` v2 storage behind the serving backends and `bare run`.
///
/// Everything that takes a [`HybridPageSource`] runs without a GPU, and serves the backends of
/// other architectures as well.
pub(super) mod v2 {
    use super::*;
    use bare_model::muse_glimmer::v2_adapter::{
        muse_compat_spec, HybridPageSource, MuseCompatIdentity, MuseHybridAdapter, MusePromptSource,
        MuseV2Layout,
        MUSE_V2_PAGE_TOKENS,
    };
    use bare_model::prefix_cache::ssd_cache::{
        checksum,
        format::{
            self, quant_flags, ArchKind, BareCompatSpec, CkptId, ExecModeWire, FormatError, GuaranteeTier, SamplerWire,
            SegUid,
        },
        index::{ckpt_filename, IndexError},
        inspect_v2::{inspect_v2_store, V2CheckpointInfo},
        lock::LockError,
        page_state::{PageBackingState, PageMetaTable, ScopedPageId},
        sampler_bridge::{runtime_build_sha256, sampler_to_wire},
        v2_store::{
            StoreError, StoreResult, V2PrefixHit, V2RestoreReport, V2SaveReport, V2Selector, V2Store,
            V2StoreConfig,
        },
    };
    use bare_model::sampling::Rng;
    use bare_server::checkpoints::{
        validate_checkpoint_tag, CheckpointError, CheckpointSelectorDto, CheckpointSummaryDto, CheckpointTierDto,
        RestoreCheckpointRequest, RestoreCheckpointResponse, SaveCheckpointRequest, SaveCheckpointResponse,
        VerifyCheckpointResponse,
    };
    use std::io::Read;

    /// `sm_121a`, the only target that BARE compiles kernels for.
    pub(crate) const SM_ARCH_CODE: u32 = 1210;
    /// Token IDs from here on stand for rows of an image.
    const TEXT_TOKENS: u32 = 202048;

    /// What a checkpoint must share with this process to be restored.
    pub(crate) fn compat_identity(
        identity: &MuseCacheIdentity,
        options: &MuseOptions,
    ) -> MuseCompatIdentity {
        let mut flags = 0;
        if options.nvfp4_kv {
            flags |= quant_flags::NVFP4_KV;
        }
        let mut drafter_fp = [0; 16];
        if let Some(drafter) = &identity.drafter {
            flags |= quant_flags::HAS_DRAFTER;
            drafter_fp[..8].copy_from_slice(&checksum(drafter.as_bytes()).to_le_bytes());
            drafter_fp[8..].copy_from_slice(&checksum(format!("bssd-v2 {drafter}").as_bytes()).to_le_bytes());
        }
        MuseCompatIdentity {
            exec_mode: match options.exec_mode {
                ExecMode::Exact => ExecModeWire::Exact,
                ExecMode::Fast => ExecModeWire::Fast,
            },
            quant_flags: flags,
            sm_arch_code: SM_ARCH_CODE,
            // Covers the `--adapter` edit as well, so `adapter_fp` has nothing to add.
            model_fingerprint: identity.checkpoint,
            adapter_fp: [0; 16],
            drafter_fp,
            runtime_build_sha256: runtime_build_sha256(),
        }
    }

    /// Marks messages on stderr.
    fn label(compat: &BareCompatSpec) -> &'static str {
        match compat.arch_kind {
            ArchKind::Qwen35 => "qwen35-prefix-cache",
            _ => "muse-prefix-cache",
        }
    }

    pub(crate) fn checkpoint_error(error: StoreError) -> CheckpointError {
        use CheckpointError::*;
        let text = error.to_string();
        match error {
            StoreError::Lock(_) => Busy(text),
            StoreError::Index(e) => match e {
                IndexError::CheckpointNotFound => NotFound(text),
                IndexError::InvalidTag(_) => InvalidTag(text),
                IndexError::StoreLocked
                | IndexError::NeedsRecovery
                | IndexError::CommitOutcomeUnknown(_)
                | IndexError::SegmentInUse(_) => Busy(text),
                IndexError::CorruptLog(_) | IndexError::DurableManifestInvalid { .. } => Integrity(text),
                IndexError::InvalidState(_) | IndexError::Io(_) => Io(text),
            },
            StoreError::Format(e) => match e {
                FormatError::Incompatible { .. } => Incompatible(text),
                FormatError::Io(_) => Io(text),
                FormatError::BadMagic
                | FormatError::UnsupportedVersion
                | FormatError::NonZeroReserved
                | FormatError::Truncated
                | FormatError::TrailingBytes
                | FormatError::InvalidField(_)
                | FormatError::CrcMismatch
                | FormatError::Sha256Mismatch => Integrity(text),
            },
            // The store finds files that contradict each other this way.
            StoreError::Invalid(_) => Integrity(text),
            StoreError::Page(_) | StoreError::Io(_) | StoreError::Source(_) => Io(text),
        }
    }

    /// Whether `verify` failed because of what is on disk, a missing file included.
    fn is_damage(error: &StoreError) -> bool {
        use std::io::ErrorKind::{NotFound, UnexpectedEof};
        match error {
            StoreError::Io(e) | StoreError::Format(FormatError::Io(e)) => matches!(e.kind(), NotFound | UnexpectedEof),
            _ => false,
        }
    }

    pub(crate) fn tier_from_dto(tier: CheckpointTierDto) -> GuaranteeTier {
        match tier {
            CheckpointTierDto::ContextOnly => GuaranteeTier::ContextOnly,
            CheckpointTierDto::KvRestore => GuaranteeTier::KvRestore,
            CheckpointTierDto::BitwiseContinuation => GuaranteeTier::BitwiseContinuation,
        }
    }

    pub(crate) fn tier_to_dto(tier: GuaranteeTier) -> CheckpointTierDto {
        match tier {
            GuaranteeTier::ContextOnly => CheckpointTierDto::ContextOnly,
            GuaranteeTier::KvRestore => CheckpointTierDto::KvRestore,
            GuaranteeTier::BitwiseContinuation => CheckpointTierDto::BitwiseContinuation,
        }
    }

    pub(crate) fn selector_from_dto(
        selector: &CheckpointSelectorDto,
    ) -> Result<V2Selector<'_>, CheckpointError> {
        match selector {
            CheckpointSelectorDto::Id(0) => Err(CheckpointError::NotFound("checkpoint IDs start at 1".into())),
            CheckpointSelectorDto::Id(id) => Ok(V2Selector::Id(CkptId(*id))),
            CheckpointSelectorDto::Tag(tag) => validate_checkpoint_tag(tag).map(|()| V2Selector::Tag(tag)),
        }
    }

    pub(crate) fn selector_to_dto(selector: V2Selector<'_>) -> CheckpointSelectorDto {
        match selector {
            V2Selector::Id(id) => CheckpointSelectorDto::Id(id.0),
            V2Selector::Tag(tag) => CheckpointSelectorDto::Tag(tag.into()),
        }
    }

    fn count(n: usize) -> u32 {
        u32::try_from(n).unwrap_or(u32::MAX)
    }

    /// The manifest of a checkpoint without its mutable state, which can take 150 MB.
    fn manifest_header(path: &Path) -> Result<format::CheckpointManifest, FormatError> {
        let mut file = File::open(path)?;
        let mut block = vec![0; format::PAGE_ALIGN];
        file.read_exact(&mut block)?;
        let bytes = format::peek_header_block_bytes(&block)?;
        block.resize(bytes.max(format::PAGE_ALIGN), 0);
        file.read_exact(&mut block[format::PAGE_ALIGN..])?;
        format::decode_checkpoint_header_block(&block)
    }

    /// An unreadable manifest is listed with the weakest tier and no tokens.
    fn summary(dir: &Path, info: V2CheckpointInfo) -> CheckpointSummaryDto {
        let path = dir.join("ckpt").join(ckpt_filename(info.ckpt_id));
        let file = path.metadata().map_or(0, |m| m.len());
        let page = manifest_header(&path).map_or(0, |m| u64::from(m.compat.stored_page_bytes));
        CheckpointSummaryDto {
            id: info.ckpt_id,
            parent_id: (info.parent_ckpt_id != 0).then_some(info.parent_ckpt_id),
            tag: info.tags.into_iter().next(),
            tier: tier_to_dto(info.recorded_tier.unwrap_or(GuaranteeTier::ContextOnly)),
            created_unix_ms: info.created_unix_ms,
            committed_tokens: count(info.token_count),
            stored_bytes: file + info.page_count as u64 * page,
            // The store has no other checkpoints with an ID.
            pinned: true,
        }
    }

    pub(crate) fn restore_response(report: &V2RestoreReport) -> RestoreCheckpointResponse {
        let context = report.achieved_tier == GuaranteeTier::ContextOnly;
        RestoreCheckpointResponse {
            id: report.ckpt_id.0,
            tier: tier_to_dto(report.achieved_tier),
            restored_tokens: count(report.restored_tokens),
            reprefill_tokens: if context { count(report.committed_tokens.len()) } else { 0 },
        }
    }

    /// Expire the pages that no longer hold what they did when the engine held `held`.
    pub(crate) fn expire_replaced(table: &mut PageMetaTable, held: &[u32], now: &[u32]) {
        let kept = held.iter().zip(now).take_while(|(a, b)| a == b).count();
        if kept < held.len() {
            bare_model::muse_glimmer::v2_adapter::invalidate_page_meta_from_pos(table, kept);
        }
    }

    /// The seed that `sampling` uses, chosen here if the request has none. Generating with it
    /// draws what generating with the clock would have.
    pub(crate) fn fixed_seed(sampling: &SamplingParams) -> SamplingParams {
        let seed = sampling.seed.unwrap_or_else(|| Rng::from_seed(None).raw_state());
        SamplingParams { seed: Some(seed), ..sampling.clone() }
    }

    /// The sampler as it was when it picked the token after `prompt` and `replied`, the tokens
    /// that the engine holds. The last token of a reply is not among those: it is picked again
    /// from the saved logits. `seeded` is the result of `fixed_seed`.
    pub(crate) fn turn_sampler(
        sampling: &SamplingParams,
        seeded: &SamplingParams,
        prompt: &[u32],
        replied: &[u32],
    ) -> Option<SamplerWire> {
        let mut history = sampling.history(prompt);
        history.extend(replied);
        let rng = (!sampling.is_greedy()).then(|| {
            let mut rng = Rng::from_seed(seeded.seed);
            // One draw per token.
            for _ in replied {
                rng.next_u64();
            }
            rng
        });
        sampler_to_wire(sampling, rng.as_ref(), &history, u32::try_from(prompt.len()).ok()?).ok()
    }

    /// `turn_sampler` for a reply that ended at `pos`. `None` if the sampler alone cannot
    /// continue it, as after a constrained reply.
    pub(crate) fn reply_sampler(
        sampling: &SamplingParams,
        seeded: &SamplingParams,
        prompt: &[u32],
        reply: &[u32],
        guided: bool,
        pos: usize,
    ) -> Option<SamplerWire> {
        let replied = &reply[..reply.len().saturating_sub(1)];
        if guided || pos != prompt.len() + replied.len() {
            return None;
        }
        turn_sampler(sampling, seeded, prompt, replied)
    }

    /// Lend the live conversation of `engine` to `f` as a page source. The pages count as
    /// replaced if `f` panics.
    fn with_adapter<R>(
        identity: &MuseCompatIdentity,
        engine: &mut MuseGlimmerEngine,
        table: &mut PageMetaTable,
        f: impl FnOnce(&mut MuseHybridAdapter) -> R,
    ) -> Result<R, String> {
        let tokens = engine.resident().to_vec();
        let adapter = MuseHybridAdapter::new(engine, identity, MUSE_V2_PAGE_TOKENS, tokens)?;
        let meta = table.clone();
        table.reset_all();
        let mut adapter = adapter.with_page_meta(meta)?;
        let result = f(&mut adapter);
        *table = adapter.into_page_meta();
        Ok(result)
    }

    /// A page table without pages. Collecting finished spills needs no more than that.
    struct TableSource<'a> {
        table: &'a mut PageMetaTable,
        compat: &'a BareCompatSpec,
    }

    const NO_PAGES: &str = "a page table has no pages to copy";

    impl HybridPageSource for TableSource<'_> {
        fn compat_spec(&self) -> BareCompatSpec {
            self.compat.clone()
        }
        fn committed_tokens(&self) -> &[u32] {
            &[]
        }
        fn full_page_count(&self) -> usize {
            0
        }
        fn tail_kv_tokens(&self) -> u16 {
            0
        }
        fn scoped_page_id(&self, _: usize) -> Result<ScopedPageId, String> {
            Err(NO_PAGES.into())
        }
        fn page_meta_table(&self) -> &PageMetaTable {
            self.table
        }
        fn page_meta_table_mut(&mut self) -> &mut PageMetaTable {
            self.table
        }
        fn gather_full_page(&self, _: usize, _: ScopedPageId, _: &mut [u8]) -> Result<(), String> {
            Err(NO_PAGES.into())
        }
        fn mutable_state_bytes(&self) -> usize {
            0
        }
        fn gather_mutable_state(&self, _: &mut [u8]) -> Result<(), String> {
            Err(NO_PAGES.into())
        }
        fn begin_restore(
            &mut self,
            _: &[u32],
            _: usize,
            _: u16,
            _: Option<&SamplerWire>,
        ) -> Result<Vec<ScopedPageId>, String> {
            Err(NO_PAGES.into())
        }
        fn scatter_full_page(&mut self, _: usize, _: ScopedPageId, _: &[u8]) -> Result<(), String> {
            Err(NO_PAGES.into())
        }
        fn scatter_mutable_state(&mut self, _: &[u8]) -> Result<(), String> {
            Err(NO_PAGES.into())
        }
        fn finish_restore(&mut self) -> Result<(), String> {
            Err(NO_PAGES.into())
        }
        fn abort_and_invalidate(&mut self) {}
    }

    /// A v2 store and the spills on their way into it.
    ///
    /// The store writes in the background and marks the pages of every finished spill in
    /// whichever page table asks next. Slots and generations of two lanes look alike, so only
    /// one lane may have spills in flight, and their results go into a copy of its table.
    /// [`Self::adopt`] then carries over the marks of pages that the lane still holds.
    ///
    /// `I` is what the engine's adapter needs to know about this process.
    pub(crate) struct V2Cache<I = MuseCompatIdentity> {
        store: V2Store,
        dir: PathBuf,
        pub(crate) identity: I,
        compat: BareCompatSpec,
        /// The lane that spilled last, and whose spills may still be in flight.
        writing: Option<usize>,
        /// Each lane's page table as of its last spill.
        spilled: Vec<Option<PageMetaTable>>,
    }

    impl<I> V2Cache<I> {
        pub(crate) fn open(
            cfg: &SsdCacheConfig,
            identity: I,
            compat: BareCompatSpec,
            lanes: usize,
        ) -> StoreResult<Self> {
            let config =
                V2StoreConfig { dir: cfg.dir.clone(), max_bytes: cfg.max_bytes, ..V2StoreConfig::default() };
            Ok(Self {
                store: V2Store::open_with_config(config)?,
                dir: cfg.dir.clone(),
                identity,
                compat,
                writing: None,
                spilled: (0..lanes).map(|_| None).collect(),
            })
        }

        /// [`Self::open`], except that another process may hold the lock of the store. This one
        /// then runs without an SSD cache.
        pub(crate) fn open_unless_locked(
            cfg: &SsdCacheConfig,
            identity: I,
            compat: BareCompatSpec,
            lanes: usize,
        ) -> Result<Option<Self>, String> {
            let label = label(&compat);
            match Self::open(cfg, identity, compat, lanes) {
                Ok(cache) => Ok(Some(cache)),
                Err(StoreError::Index(IndexError::StoreLocked) | StoreError::Lock(LockError::AlreadyLocked(_))) => {
                    eprintln!(
                        "[{label}] {} is in use by another process; running without SSD cache and checkpoints",
                        cfg.dir.display()
                    );
                    Ok(None)
                }
                Err(e) => Err(format!("{}: {e}", cfg.dir.display())),
            }
        }

        /// Take note of finished spills, or with `wait`, of all of them.
        fn collect(&mut self, wait: bool) -> StoreResult<()> {
            let Some(lane) = self.writing else { return Ok(()) };
            let Some(table) = self.spilled[lane].as_mut() else { return Ok(()) };
            let mut source = TableSource { table, compat: &self.compat };
            if wait {
                self.store.finish_lru_spills(&mut source)?;
                self.writing = None;
            } else {
                self.store.poll_lru_spills(&mut source)?;
            }
            Ok(())
        }

        /// Whether `lane` can spill without waiting for the spills of another one.
        pub(crate) fn ready_for(&mut self, lane: usize) -> Result<bool, String> {
            self.collect(false).map_err(|e| e.to_string())?;
            if self.writing.is_some_and(|w| w != lane) {
                if self.store.stats().pending_spill_bytes > 0 {
                    return Ok(false);
                }
                self.writing = None;
            }
            Ok(true)
        }

        /// Mark the pages in `table`, that of `lane`, which its spills have stored meanwhile.
        fn adopt(&mut self, lane: usize, table: &mut PageMetaTable) {
            let Some(spilled) = &self.spilled[lane] else { return };
            let page = self.compat.page_tokens;
            for slot in 0..table.len() as u32 {
                let (Ok(id), Ok(then)) = (table.current_id(slot), spilled.current_id(slot)) else { return };
                // Keep a checkpoint's copy. A copy in the LRU part may be evicted by now.
                let durable = match table.backing(id) {
                    Ok(PageBackingState::Backed { seg_uid, .. }) => self.store.is_protected_from_lru(SegUid(seg_uid)),
                    _ => false,
                };
                // Equal generations mean equal contents.
                if let (true, false, Ok(PageBackingState::Backed { seg_uid, slot_idx, page_crc32c })) =
                    (id == then, durable, spilled.backing(then))
                {
                    let _ = table.mark_backed(id, page, page, seg_uid, slot_idx, page_crc32c);
                }
            }
            if self.writing != Some(lane) {
                self.spilled[lane] = None;
            }
        }

        /// Whether everything that `lane` spilled is on disk, so that its next spill can reuse
        /// those pages. With `wait`, wait for that first.
        pub(crate) fn landed(&mut self, lane: usize, wait: bool) -> Result<bool, String> {
            if self.writing != Some(lane) {
                return Ok(true);
            }
            self.collect(wait).map_err(|e| e.to_string())?;
            Ok(wait || self.store.stats().pending_spill_bytes == 0)
        }

        /// Store the conversation of `lane` in the background, reusing the pages that earlier
        /// turns wrote. Returns whether it is new on SSD.
        pub(crate) fn spill_from(
            &mut self,
            lane: usize,
            source: &mut dyn HybridPageSource,
        ) -> StoreResult<bool> {
            if self.writing.is_some_and(|w| w != lane) {
                self.collect(true)?;
            } else if let Err(e) = self.collect(false) {
                eprintln!("[{}] SSD spill failed: {e}", label(&self.compat));
            }
            self.adopt(lane, source.page_meta_table_mut());
            if !self.store.enqueue_lru_spill(source)? {
                return Ok(false);
            }
            self.spilled[lane] = Some(source.page_meta_table().clone());
            self.writing = Some(lane);
            Ok(true)
        }

        /// The stored conversation that saves more than `known` tokens of `prompt`.
        pub(crate) fn lookup(&mut self, prompt: &[u32], known: usize) -> Option<V2PrefixHit> {
            let compat = self.compat.clone();
            self.lookup_as(&compat, prompt, known)
        }

        /// `lookup` for state that was saved under `compat`.
        pub(crate) fn lookup_as(
            &mut self,
            compat: &BareCompatSpec,
            prompt: &[u32],
            known: usize,
        ) -> Option<V2PrefixHit> {
            if let Err(e) = self.collect(false) {
                eprintln!("[{}] SSD spill failed: {e}", label(&self.compat));
            }
            let hit = self.store.best_prefix_match(prompt, compat, GuaranteeTier::KvRestore, false);
            hit.filter(|hit| hit.matched_tokens > known)
        }

        /// Restore `hit` into `target`.
        pub(crate) fn restore_hit_into(
            &self,
            target: &mut dyn HybridPageSource,
            hit: &V2PrefixHit,
        ) -> StoreResult<V2RestoreReport> {
            let tier = GuaranteeTier::KvRestore;
            match (hit.lru_id, hit.ckpt_id) {
                (Some(id), _) => self.store.restore_lru(id, target, tier, false),
                (None, Some(id)) => self.store.restore_by_selector(V2Selector::Id(id), target, tier, false),
                (None, None) => Err(IndexError::CheckpointNotFound.into()),
            }
        }

        /// Restore the checkpoint that `req` asks for into `target`. If only its tokens are
        /// usable, this leaves `target` alone.
        pub(crate) fn restore_into(
            &self,
            target: &mut dyn HybridPageSource,
            req: &RestoreCheckpointRequest,
        ) -> Result<V2RestoreReport, CheckpointError> {
            let selector = selector_from_dto(&req.selector)?;
            let tier = tier_from_dto(req.min_tier);
            let report = self.store.restore_by_selector(selector, target, tier, req.allow_context_fallback);
            report.map_err(checkpoint_error)
        }

        /// A failed commit leaves the store locked up until it has read its log again.
        fn recover(&mut self, error: StoreError) -> CheckpointError {
            if matches!(error, StoreError::Index(IndexError::NeedsRecovery | IndexError::CommitOutcomeUnknown(_))) {
                if let Err(e) = self.store.recover_in_place() {
                    eprintln!("[{}] checkpoint recovery failed: {e}", label(&self.compat));
                }
            }
            checkpoint_error(error)
        }

        /// Every checkpoint with an ID is pinned, whether or not `req.pin` asks for it.
        pub(crate) fn save_from(
            &mut self,
            lane: usize,
            source: &mut dyn HybridPageSource,
            req: &SaveCheckpointRequest,
        ) -> Result<SaveCheckpointResponse, CheckpointError> {
            if let Some(tag) = &req.tag {
                validate_checkpoint_tag(tag)?;
            }
            if req.tier == CheckpointTierDto::BitwiseContinuation {
                let missing = if self.compat.exec_mode != ExecModeWire::Exact {
                    Some("a bitwise continuation needs --mode exact")
                } else if source.export_sampler().is_none() {
                    Some("the conversation has no sampler state to continue with")
                } else {
                    None
                };
                if let Some(reason) = missing {
                    return Err(CheckpointError::Incompatible(reason.into()));
                }
            }
            self.adopt(lane, source.page_meta_table_mut());
            let saved = self.store.save_pinned(source, None, req.tag.as_deref(), tier_from_dto(req.tier));
            let report = saved.map_err(|e| self.recover(e))?;
            self.save_response(&report)
        }

        fn save_response(&self, report: &V2SaveReport) -> Result<SaveCheckpointResponse, CheckpointError> {
            Ok(SaveCheckpointResponse {
                checkpoint: self.checkpoint(report.ckpt_id)?,
                written_bytes: report.bytes_written,
            })
        }

        pub(crate) fn list(&self) -> Result<Vec<CheckpointSummaryDto>, CheckpointError> {
            let live = self.store.list_checkpoints().map_err(checkpoint_error)?;
            let status = inspect_v2_store(&self.dir).map_err(CheckpointError::Io)?;
            let infos = status.checkpoints.into_iter();
            let listed = infos.filter(|info| live.iter().any(|c| c.ckpt_id == info.ckpt_id));
            Ok(listed.map(|info| summary(&self.dir, info)).collect())
        }

        fn checkpoint(&self, id: CkptId) -> Result<CheckpointSummaryDto, CheckpointError> {
            let found = self.list()?.into_iter().find(|c| c.id == id.0);
            found.ok_or_else(|| CheckpointError::NotFound(format!("no checkpoint has the ID {}", id.0)))
        }

        fn resolve(&self, selector: &CheckpointSelectorDto) -> Result<CkptId, CheckpointError> {
            match selector_from_dto(selector)? {
                V2Selector::Id(id) => Ok(id),
                V2Selector::Tag(tag) => self
                    .store
                    .resolve_tag(tag)
                    .map_err(checkpoint_error)?
                    .ok_or_else(|| CheckpointError::NotFound(format!("no checkpoint has the tag {tag:?}"))),
            }
        }

        /// Damage is a result, not an error.
        pub(crate) fn verify(
            &self,
            selector: &CheckpointSelectorDto,
        ) -> Result<VerifyCheckpointResponse, CheckpointError> {
            let id = self.resolve(selector)?;
            let bytes_checked = self.checkpoint(id)?.stored_bytes;
            let failed = |error: String| VerifyCheckpointResponse {
                id: id.0,
                valid: false,
                pages_checked: 0,
                bytes_checked: 0,
                error: Some(error),
            };
            match self.store.verify(V2Selector::Id(id)) {
                Ok(report) => Ok(VerifyCheckpointResponse {
                    id: id.0,
                    valid: report.mutable_state_ok,
                    pages_checked: count(report.verified_pages),
                    bytes_checked,
                    error: None,
                }),
                Err(e) if is_damage(&e) => Ok(failed(e.to_string())),
                Err(e) => match checkpoint_error(e) {
                    CheckpointError::Integrity(reason) => Ok(failed(reason)),
                    e => Err(e),
                },
            }
        }

        pub(crate) fn unpin(
            &mut self,
            selector: &CheckpointSelectorDto,
        ) -> Result<(), CheckpointError> {
            let id = self.resolve(selector)?;
            self.store.unpin_checkpoint(id).map_err(|e| self.recover(e))
        }
    }

    /// What needs a [`MuseGlimmerEngine`].
    impl V2Cache {
        /// Open the store of `options`, if there is one.
        pub(crate) fn for_engine(
            engine: &MuseGlimmerEngine,
            identity: &MuseCacheIdentity,
            options: &MuseOptions,
            lanes: usize,
        ) -> Result<Option<Self>, String> {
            let Some(cfg) = &options.ssd_cache else { return Ok(None) };
            let identity = compat_identity(identity, options);
            let layout = MuseV2Layout::from_engine(engine, MUSE_V2_PAGE_TOKENS)?;
            let compat = muse_compat_spec(&layout, &identity)?;
            Self::open_unless_locked(cfg, identity, compat, lanes)
        }

        pub(crate) fn spill(
            &mut self,
            lane: usize,
            engine: &mut MuseGlimmerEngine,
            table: &mut PageMetaTable,
        ) -> Result<bool, String> {
            if engine.resident().is_empty() {
                return Ok(false);
            }
            let identity = self.identity.clone();
            with_adapter(&identity, engine, table, |source| self.spill_from(lane, source))?.map_err(|e| e.to_string())
        }

        /// Store the end of the last prompt of `lane`. The client may leave the reasoning out of
        /// the next prompt, which then continues this state only.
        /// Call this once the spill of the whole turn has [`Self::landed`], or the pages of the
        /// prompt are written twice.
        pub(crate) fn spill_boundary(
            &mut self,
            lane: usize,
            engine: &mut MuseGlimmerEngine,
            table: &mut PageMetaTable,
            boundary: PromptBoundary,
        ) -> Result<bool, String> {
            let identity = self.identity.clone();
            with_adapter(&identity, engine, table, |adapter| {
                let mut source = MusePromptSource::new(adapter, boundary)?;
                self.spill_from(lane, &mut source).map_err(|e| e.to_string())
            })?
        }

        /// Replace the conversation in `engine` with `hit`. On failure the engine holds either
        /// what it did or nothing.
        pub(crate) fn restore_hit(
            &mut self,
            engine: &mut MuseGlimmerEngine,
            table: &mut PageMetaTable,
            hit: &V2PrefixHit,
        ) -> Result<(), String> {
            with_adapter(&self.identity, engine, table, |target| self.restore_hit_into(target, hit))?
            .map(|_| ())
            .map_err(|e| e.to_string())
        }

        pub(crate) fn save(
            &mut self,
            lane: usize,
            engine: &mut MuseGlimmerEngine,
            table: &mut PageMetaTable,
            sampler: Option<SamplerWire>,
            req: &SaveCheckpointRequest,
        ) -> Result<SaveCheckpointResponse, CheckpointError> {
            if engine.resident().is_empty() {
                return Err(nothing_to_save());
            }
            let identity = self.identity.clone();
            with_adapter(&identity, engine, table, |source| {
                source.set_sampler(sampler);
                self.save_from(lane, source, req)
            })
            .map_err(CheckpointError::Io)?
        }

        /// Restore a checkpoint into `engine`. If only its tokens are usable, this runs them as a
        /// prompt in chunks of `chunk`, so the engine holds the conversation either way.
        /// `reprefill_tokens` then counts tokens that have run already, and the sampler is lost.
        pub(crate) fn restore(
            &mut self,
            engine: &mut MuseGlimmerEngine,
            table: &mut PageMetaTable,
            req: &RestoreCheckpointRequest,
            chunk: usize,
        ) -> Result<(RestoreCheckpointResponse, Option<SamplerWire>), CheckpointError> {
            let (report, sampler) = with_adapter(&self.identity, engine, table, |target| {
                (self.restore_into(target, req), target.export_sampler())
            })
            .map_err(CheckpointError::Io)?;
            let report = report?;
            let response = restore_response(&report);
            if report.achieved_tier != GuaranteeTier::ContextOnly {
                return Ok((response, sampler));
            }
            let tokens = &report.committed_tokens;
            check_reprefill(tokens, engine.max_seq_len())?;
            table.reset_all();
            reprefill(engine, tokens, chunk).map_err(CheckpointError::Io)?;
            Ok((response, None))
        }
    }

    pub(crate) fn nothing_to_save() -> CheckpointError {
        CheckpointError::NotFound("no committed conversation state to save".into())
    }

    /// Whether the tokens of a checkpoint can run as a prompt.
    pub(crate) fn check_reprefill(
        tokens: &[u32],
        capacity: usize,
    ) -> Result<(), CheckpointError> {
        let reason = if tokens.is_empty() || tokens.len() > capacity {
            format!("{} tokens do not fit in a context of {capacity}", tokens.len())
        } else if tokens.iter().any(|&id| id >= TEXT_TOKENS) {
            "it contains images, whose pixels a checkpoint does not keep".into()
        } else {
            return Ok(());
        };
        Err(CheckpointError::Incompatible(format!("cannot run the saved tokens again: {reason}")))
    }

    fn reprefill(engine: &mut MuseGlimmerEngine, tokens: &[u32], chunk: usize) -> Result<(), String> {
        engine.set_visual_rows(Vec::new())?;
        engine.reset_caches()?;
        // At least one token is left for the call that computes logits.
        let (first, last) = tokens.split_at((tokens.len() - 1) / chunk * chunk);
        for tokens in first.chunks(chunk) {
            prefill_chunk(engine, tokens)?;
        }
        engine.prefill(last).map(|_| ())
    }
}

/// A configured engine and what its prefix caches need.
struct Loaded {
    engine: MuseGlimmerEngine,
    tok: Arc<BareTokenizer>,
    guard: MemoryGuard,
    identity: MuseCacheIdentity,
}

impl Loaded {
    /// Fails before reading any weights if `lanes` lanes don't fit in memory.
    fn new(
        dir: &Path,
        options: &MuseOptions,
        draft: &Option<(PathBuf, usize)>,
        lanes: usize,
    ) -> Result<Self, String> {
        options.validate()?;
        let env = std::env::var(VERIFY_WIDTH_ENV).ok();
        let width = resolve_verify_width(options.verify_width, env.as_deref())?;
        startup::step(Step::Plan);
        let adapter = options
            .adapter
            .as_deref()
            .map(MuseAdapter::open)
            .transpose()?;
        if let Some(adapter) = &adapter {
            startup::report(Event::Projection(adapter_summary(adapter)));
        }
        let tok = Arc::new(tokenizer(dir)?);
        let workspace = match draft {
            // Only adaptive trees take co-drafter proposals.
            Some((_, 0)) if options.exec_mode == ExecMode::Fast => index_workspace(&options.codrafter, &tok)?,
            _ if !options.codrafts(!options.codrafter.workspace.is_empty()) => None,
            _ => {
                let note = "CPU co-drafter: unused without --mode fast and an adaptive DFlash-2 drafter";
                startup::diagnostic(|| note.into(), |_| "codrafter=unused".into());
                None
            }
        };
        let cap = options.context.unwrap_or(DEFAULT_CONTEXT);
        startup::report(Event::Context(cap));
        startup::report(Event::Dense("nvfp4"));
        let guard = MemoryGuard::new(options.mem_cfg.clone());
        if lanes > 1 {
            let plan = LanePlan {
                lanes,
                max_seq_len: cap,
                nvfp4_kv: options.nvfp4_kv,
                drafted: draft.is_some(),
                prefix_slots: options.prefix_slots.unwrap_or(1),
            };
            let budget = guard.compute_budget(0).map_err(|e| e.to_string())?;
            plan.check(&MuseGlimmerConfig::from_dir(dir)?, budget.hard_ceiling_bytes)?;
        }
        let dev = CudaDevice::get(0).map_err(|e| e.to_string())?;
        let ctx = CudaContext::primary(&dev).map_err(|e| e.to_string())?;
        startup::step(Step::Weights);
        let assistant = draft.as_ref().map(|(path, steps)| (path.as_path(), *steps));
        let mut engine = match (adapter, assistant) {
            (Some(edit), _) => {
                MuseGlimmerEngine::load_with_adapter(dir, ctx, &guard, cap, assistant, &edit)?
            }
            (None, Some((path, steps))) => {
                MuseGlimmerEngine::load_with_dflash2(dir, ctx, &guard, cap, path, steps)?
            }
            (None, None) => MuseGlimmerEngine::load(dir, ctx, &guard, cap)?,
        };
        engine.set_exec_mode(options.exec_mode)?;
        engine.set_nvfp4_kv(options.nvfp4_kv)?;
        engine.set_verify_width(width)?;
        let adaptive = draft.as_ref().is_some_and(|&(_, steps)| steps == 0);
        let codrafts = adaptive && options.codrafts(workspace.is_some());
        engine.set_workspace_index(workspace);
        engine.configure_codrafter(codrafts, options.codrafter.calib);
        // The engine starts with the full head.
        if let (Some(_), Some(rows)) = (draft, options.shortlist_rows()) {
            engine.configure_shortlist(&dir.join("tokenizer.json"), Some(rows))?;
        }
        startup::step(Step::Cache);
        let drafter = assistant.map(|(path, _)| path);
        let identity =
            MuseCacheIdentity::from_engine(dir, &engine, options.exec_mode, options.nvfp4_kv, drafter)?;
        Ok(Self { engine, tok, guard, identity })
    }
}

impl Backend {
    fn load(
        dir: &Path,
        model_id: String,
        options: MuseOptions,
        draft: Option<(PathBuf, usize)>,
    ) -> Result<Self, String> {
        let Loaded { engine, tok, guard, identity } = Loaded::new(dir, &options, &draft, 1)?;
        let slots = options.prefix_slots.unwrap_or(1);
        let v2_store = V2Cache::for_engine(&engine, &identity, &options, 1)?;
        let cache = MusePrefixCache::new(slots, &engine, &guard, identity, None)?;
        Ok(Self {
            v2_store,
            v2_page_meta: PageMetaTable::new(engine.max_seq_len().div_ceil(MUSE_V2_PAGE_TOKENS)),
            v2_held: Vec::new(),
            last_sampler: None,
            engine,
            cache,
            tok,
            dir: dir.to_path_buf(),
            guard,
            model_id,
            options,
            vision: None,
            vocabulary: None,
            decoded: DecodedImages::default(),
            unsaved: false,
            reasoned: false,
            tap: Tap::default(),
        })
    }
    pub(super) fn capacity(&self) -> usize {
        self.engine.max_seq_len()
    }
    pub(super) fn execution_label(&self) -> String {
        self.options.execution_label(self.engine.adapter_id())
    }
    pub(super) fn for_chat(
        dir: &Path,
        id: String,
        opts: &super::EngineOptions,
    ) -> Result<Self, String> {
        let draft = assistant(&opts.drafter_choice, opts.draft_steps, dir);
        Self::load(dir, id, MuseOptions::for_engine(opts)?, draft)
    }

    /// Store the last turn on SSD, if that is enabled. After reasoning also store the end of its
    /// prompt, which waits until the disk has the turn.
    fn save_turn(&mut self) -> bool {
        if !std::mem::take(&mut self.unsaved) {
            return false;
        }
        let reasoned = std::mem::take(&mut self.reasoned);
        self.track_pages();
        let Some(v2) = &mut self.v2_store else { return false };
        let failed = |e| {
            eprintln!("[muse-prefix-cache] SSD spill failed: {e}");
            false
        };
        let (engine, table) = (&mut self.engine, &mut self.v2_page_meta);
        let mut stored = v2.spill(0, engine, table).unwrap_or_else(failed);
        if let Some(boundary) = reasoned.then(|| self.cache.prompt_boundary(engine)).flatten() {
            let landed = v2.landed(0, true);
            stored |= landed.and_then(|_| v2.spill_boundary(0, engine, table, boundary)).unwrap_or_else(failed);
        }
        self.track_pages();
        stored
    }

    /// Expire the pages that the engine dropped or replaced since the last call.
    fn track_pages(&mut self) {
        if self.v2_store.is_some() {
            v2::expire_replaced(&mut self.v2_page_meta, &self.v2_held, self.engine.resident());
            self.v2_held.clear();
            self.v2_held.extend_from_slice(self.engine.resident());
        }
    }

    /// Make the live state the longest prefix of `ids` in memory or on SSD.
    fn prepare(&mut self, ids: &[u32]) -> Result<PrefixPick, String> {
        self.track_pages();
        let mut pick = self.cache.prepare(&mut self.engine, ids)?;
        self.track_pages();
        if pick.restored_slot.is_some() {
            // Pages that both conversations share were still computed separately.
            self.v2_page_meta.reset_all();
        }
        let Some(v2) = &mut self.v2_store else { return Ok(pick) };
        if let Some(hit) = v2.lookup(ids, pick.reuse) {
            match v2.restore_hit(&mut self.engine, &mut self.v2_page_meta, &hit) {
                Ok(()) => pick.ssd_restored = true,
                Err(e) => eprintln!("[muse-prefix-cache] SSD restore failed: {e}"),
            }
            pick.reuse = self.engine.pos();
            self.v2_held = self.engine.resident().to_vec();
        }
        Ok(pick)
    }

    fn generate(
        &mut self,
        p: &GenerateParams,
        wire: Option<&WireChat>,
        sampling: &SamplingParams,
        cancelled: &dyn Fn() -> bool,
        event: &mut dyn FnMut(StreamEvent) -> bool,
    ) -> Result<(GenOutput, GenerateStats), String> {
        let started = Instant::now();
        let image = |src: &str| self.decoded.take(src).map_or_else(|| load_image(src), Ok);
        let Prompt { ids, images } = request_prompt(&self.tok, p, wire, self.capacity(), &image)?;
        let (tools, choice) = request_tools(p)?;
        let schema = request_schema(&p.response_format)?;
        let forced = matches!(choice, MuseToolChoice::Required | MuseToolChoice::Named(_));
        if self.vocabulary.is_none() && (schema.is_some() || forced) {
            self.vocabulary = Some(Arc::new(TokenVocabulary::from_dir(&self.dir)?));
        }
        let vocabulary = self.vocabulary.clone();
        let mut guide =
            vocabulary.as_deref().and_then(|v| MuseGuide::new(schema.as_ref(), tools, &choice, v));

        self.save_turn();
        self.last_sampler = None;
        let pick = self.prepare(&ids)?;
        let cached_tokens = pick.reuse;
        if cancelled()
            || !event(StreamEvent::Start {
                prompt_tokens: ids.len(),
                cached_tokens,
            })
        {
            return Err("request cancelled".into());
        }
        // Also clears the rows of a request that was cancelled.
        let mut visual = Vec::new();
        if needs_vision(&images, cached_tokens) {
            self.engine.ctx().set_current().map_err(|e| e.to_string())?;
            let vision = load_vision(&mut self.vision, &self.dir, &self.guard)?;
            visual = visual_rows(vision, &self.engine, &self.guard, &images, cached_tokens)?;
        }
        self.engine.set_visual_rows(visual)?;
        let mut first = None;
        // Bound the time between cancellation checks on the single serving lane. Only the
        // last chunk needs logits.
        let mut chunks = ids[cached_tokens..].chunks(self.options.prefill_chunk).peekable();
        while let Some(chunk) = chunks.next() {
            if cancelled() {
                return Err("request cancelled".into());
            }
            if chunks.peek().is_some() {
                prefill_chunk(&mut self.engine, chunk)?;
            } else {
                first = Some(self.engine.prefill(chunk)?);
            }
            if !event(StreamEvent::PrefillTokens(chunk.len())) {
                return Err("request cancelled".into());
            }
        }
        self.engine.set_visual_rows(Vec::new())?;
        if cancelled() {
            return Err("request cancelled".into());
        }
        self.cache.checkpoint_prompt(&mut self.engine)?;
        let first = first.ok_or("empty Muse Glimmer prefill")?;
        let (proposed, accepted) = self.engine.dflash2_counts();
        let before = (proposed, accepted, self.engine.dflash2_rounds());
        let seeded = v2::fixed_seed(sampling);
        let replied = Replied::generate(
            &mut self.engine, &self.tok, &ids, first, p, &seeded, guide.as_mut(), (tools, choice),
            &self.tap, cancelled, event, started,
        )?;
        self.unsaved = true;
        self.reasoned = false;
        let (gen, reply) = replied.result?;
        self.reasoned = reply.reasoning_tokens.is_some();
        if self.v2_store.is_some() {
            let (reply, pos) = (&gen.token_ids, self.engine.pos());
            self.last_sampler = v2::reply_sampler(sampling, &seeded, &ids, reply, guide.is_some(), pos);
        }
        let (proposed, accepted) = self.engine.dflash2_counts();
        let after = (proposed, accepted, self.engine.dflash2_rounds());
        let stats = request_stats(reply, ids.len(), &pick, before, after);
        Ok((gen, stats))
    }
}

/// The images with rows after the first `cached` tokens.
fn uncached(images: &[(usize, Patches)], cached: usize) -> impl Iterator<Item = &(usize, Patches)> {
    images.iter().filter(move |(pos, image)| pos + image.rows() > cached)
}

/// Whether any image has rows that have yet to run.
fn needs_vision(images: &[(usize, Patches)], cached: usize) -> bool {
    uncached(images, cached).next().is_some()
}

/// The encoder, loaded on first use. Takes seconds then, but no access to the engine: the
/// encoder has its own memory and stream, so other lanes may decode meanwhile.
fn load_vision<'a>(
    vision: &'a mut Option<MuseGlimmerVisionEncoder>,
    dir: &Path,
    guard: &MemoryGuard,
) -> Result<&'a MuseGlimmerVisionEncoder, String> {
    if vision.is_none() {
        *vision = Some(MuseGlimmerVisionEncoder::load(dir, guard)?);
    }
    Ok(vision.as_ref().unwrap())
}

/// Encode the images whose rows have yet to run.
fn visual_rows(
    vision: &MuseGlimmerVisionEncoder,
    engine: &MuseGlimmerEngine,
    guard: &MemoryGuard,
    images: &[(usize, Patches)],
    cached: usize,
) -> Result<Vec<VisualRows>, String> {
    let mut out = Vec::new();
    engine.ctx().set_current().map_err(|e| e.to_string())?;
    for (pos, image) in uncached(images, cached) {
        let features = vision.encode(image, guard)?;
        let bytes: Vec<u8> = features.iter().flat_map(|v| v.to_le_bytes()).collect();
        let buffer = DeviceBuffer::alloc(bytes.len()).map_err(|e| e.to_string())?;
        bare_cuda::copy_to_device_sync(buffer.as_device_ptr(), &bytes).map_err(|e| e.to_string())?;
        out.push(VisualRows { pos: *pos, rows: image.rows(), features: Arc::new(buffer) });
    }
    Ok(out)
}

/// Run a prompt chunk that needs no prediction, and wait for it.
fn prefill_chunk(engine: &mut MuseGlimmerEngine, chunk: &[u32]) -> Result<(), String> {
    engine.prefill_tokens_no_logits(chunk)?;
    // No logits copy to wait on here. Report only completed KV writes
    // and don't let later chunks queue ahead of cancellation.
    if let Err(e) = engine.stream().synchronize() {
        engine.reset_caches()?;
        return Err(e.to_string());
    }
    Ok(())
}

/// A decoded reply. The engine holds its tokens even if `result` is an error.
struct Replied {
    /// Statistics lack what only the prompt and the drafter know.
    result: Result<(GenOutput, GenerateStats), String>,
}

impl Replied {
    /// Generate from the prediction `first` of the last prompt token.
    #[allow(clippy::too_many_arguments)] // engine, prompt, sampler and the request
    fn generate(
        engine: &mut dyn BareModelEngine,
        tok: &BareTokenizer,
        ids: &[u32],
        first: u32,
        p: &GenerateParams,
        sampling: &SamplingParams,
        mut guide: Option<&mut MuseGuide>,
        (tools, choice): (&[Value], MuseToolChoice),
        tap: &Tap,
        cancelled: &dyn Fn() -> bool,
        event: &mut dyn FnMut(StreamEvent) -> bool,
        started: Instant,
    ) -> Result<Self, String> {
        let tracer = Tracer::new(tap, |ids| tok.decode(ids, false).ok());
        let event: &mut dyn FnMut(StreamEvent) -> bool = &mut |ev| {
            tracer.observe(&ev);
            event(ev)
        };
        let mut decoder = tok.byte_level_decoder()?;
        let mut reply = Reply {
            parser: p.is_chat.then(|| MuseStreamParser::new(tools, choice, true)),
            stops: StopText::default(),
            stop_strings: &sampling.stop,
            matched: None,
            separate: false,
            sent: false,
            reasoning_tokens: 0,
            tool_calls: 0,
        };
        let mut error = None;
        let mut connected = true;
        let gen = generate_guided_stream(
            engine,
            sampling.history(ids),
            first,
            p.max_tokens,
            sampling,
            guide.as_deref_mut().map(|g| g as &mut dyn TokenGuide),
            &mut |tokens| {
                for &id in tokens {
                    connected = connected && !cancelled() && event(StreamEvent::OutputTokens(1));
                    if !connected {
                        return false;
                    }
                    let delta = match decoder.step(id) {
                        Ok(d) => d,
                        Err(e) => {
                            error = Some(e);
                            return false;
                        }
                    };
                    let running = reply.push(id, delta, event);
                    let in_tool = reply.parser.as_ref().is_some_and(MuseStreamParser::in_tool_body);
                    tracer.token(id, in_tool, event);
                    if !running {
                        connected = reply.matched.is_some();
                        return false;
                    }
                }
                true
            },
            started,
        )?;
        let reasoning = reply.reasoning_tokens > 0;
        if let Some(e) = error {
            return Ok(Self { result: Err(e) });
        }
        if connected && !cancelled() {
            reply.finish(decoder.finish(), event);
        }
        tracer.finish(event);
        let complete = guide.is_some_and(|g| g.json_complete())
            || gen.token_ids.last().is_some_and(|&id| engine.is_stop_token(id));
        let stats = GenerateStats {
            completion_tokens: gen.token_ids.len(),
            ttft_ms: Some(gen.prefill_ms),
            decode_tok_s: Some(gen.decode_tok_s),
            finish_reason: if !complete && reply.matched.is_none() {
                "length"
            } else if reply.tool_calls > 0 {
                "tool_calls"
            } else {
                "stop"
            }
            .into(),
            stop_sequence: reply.matched.map(str::to_owned),
            reasoning_tokens: reasoning.then_some(reply.reasoning_tokens),
            ..Default::default()
        };
        Ok(Self { result: Ok((gen, stats)) })
    }
}

/// Complete the statistics of a reply. `before` and `after` are the proposed and accepted
/// tokens and the drafted rounds of its sequence.
fn request_stats(
    reply: GenerateStats,
    prompt_tokens: usize,
    pick: &PrefixPick,
    before: (usize, usize, usize),
    after: (usize, usize, usize),
) -> GenerateStats {
    let draft = draft_stats(after.0 - before.0, after.1 - before.1, after.2 - before.2);
    GenerateStats {
        prompt_tokens,
        cached_tokens: pick.reuse,
        prefix_cache_hit: Some(pick.reuse > 0),
        ssd_restored: pick.ssd_restored,
        ssd_spilled: pick.ssd_spilled,
        accept_rate_pct: draft.accept_rate_pct,
        mean_k: draft.mean_k,
        accepted_per_round: draft.accepted_per_round,
        ..reply
    }
}

const MUSE_PREFIX_TOKEN_CACHE_CAP: usize = 16;

#[derive(Clone, Debug, PartialEq, Eq)]
struct MusePrefixTokenCacheKey {
    json: Vec<u8>,
    options: Vec<u8>,
}

#[derive(Default)]
struct MusePrefixTokenCache {
    entries: VecDeque<(MusePrefixTokenCacheKey, Vec<u32>)>,
}

impl MusePrefixTokenCache {
    fn get(&mut self, key: &MusePrefixTokenCacheKey) -> Option<Vec<u32>> {
        let index = self.entries.iter().position(|(held, _)| held == key)?;
        let entry = self.entries.remove(index).expect("just found");
        let tokens = entry.1.clone();
        self.entries.push_back(entry);
        Some(tokens)
    }

    fn put(&mut self, key: MusePrefixTokenCacheKey, tokens: Vec<u32>) {
        if let Some(index) = self.entries.iter().position(|(held, _)| held == &key) {
            self.entries.remove(index);
        }
        if self.entries.len() == MUSE_PREFIX_TOKEN_CACHE_CAP {
            self.entries.pop_front();
        }
        self.entries.push_back((key, tokens));
    }

    #[cfg(test)]
    fn len(&self) -> usize {
        self.entries.len()
    }
}

fn muse_prefix_token_cache() -> &'static Mutex<MusePrefixTokenCache> {
    static CACHE: OnceLock<Mutex<MusePrefixTokenCache>> = OnceLock::new();
    CACHE.get_or_init(|| Mutex::new(MusePrefixTokenCache::default()))
}

/// Byte offset just after the opening system turn, which already holds tools.
fn muse_system_prefix_end(rendered: &str) -> Option<usize> {
    rendered.find("<|eot|>").map(|at| at + "<|eot|>".len())
}

fn muse_leading_json(messages_json: &str, options_json: &str) -> MusePrefixTokenCacheKey {
    let leading = serde_json::from_str::<Value>(messages_json)
        .ok()
        .and_then(|value| value.as_array().cloned())
        .map(|messages| {
            let leading: Vec<Value> = messages
                .into_iter()
                .take_while(|message| {
                    matches!(message["role"].as_str(), Some("system" | "developer"))
                })
                .collect();
            serde_json::to_vec(&leading).unwrap_or_else(|_| messages_json.as_bytes().to_vec())
        })
        .unwrap_or_else(|| messages_json.as_bytes().to_vec());
    MusePrefixTokenCacheKey {
        json: leading,
        options: options_json.as_bytes().to_vec(),
    }
}

fn muse_tokenize_with_prefix_cache(
    tok: &BareTokenizer,
    messages_json: &str,
    options_json: &str,
    rendered: &str,
    cacheable: bool,
) -> Result<Vec<u32>, String> {
    let Some(prefix_end) = muse_system_prefix_end(rendered).filter(|_| cacheable) else {
        return tok.encode(rendered, false);
    };
    let key = muse_leading_json(messages_json, options_json);
    if let Some(prefix) = muse_prefix_token_cache()
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .get(&key)
    {
        let mut ids = prefix;
        ids.extend(tok.encode(&rendered[prefix_end..], false)?);
        return Ok(ids);
    }
    let ids = tok.encode(rendered, false)?;
    let prefix = tok.encode(&rendered[..prefix_end], false)?;
    if ids.starts_with(&prefix) {
        muse_prefix_token_cache()
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .put(key, prefix);
    }
    Ok(ids)
}

/// Render and tokenize a request, keeping its decoded images for the generation.
fn validator(tok: Arc<BareTokenizer>, cap: usize, decoded: DecodedImages) -> RequestValidator {
    Arc::new(move |p| {
        let prompt = request_prompt(&tok, p, None, cap, &load_image)?;
        decoded.put(&p.image_urls, prompt.images);
        Ok(())
    })
}

impl InferenceBackend for Backend {
    fn set_xray_active(&mut self, active: Arc<AtomicUsize>) {
        self.tap = Tap::new(active);
        self.engine.set_xray(self.tap.clone());
    }
    fn reports_xray(&self) -> bool {
        true
    }
    fn model_id(&self) -> &str {
        &self.model_id
    }
    fn vmm_stats(&self) -> Option<bare_server::VmmMetricsSnapshot> {
        let stats = self.engine.vmm_stats();
        Some(bare_server::VmmMetricsSnapshot {
            reserved_virtual_bytes: stats.reserved_bytes as u64,
            committed_physical_bytes: stats.committed_bytes as u64,
            peak_committed_bytes: stats.peak_committed_bytes as u64,
            denied_total: self.engine.vmm_denied_total(),
        })
    }
    fn max_seq_len(&self) -> Option<usize> {
        Some(self.capacity())
    }
    fn strict_text_api() -> bool {
        false
    }
    fn default_reasoning_effort() -> Option<f32> {
        Some(DEFAULT_EFFORT)
    }
    /// Keeps the key order of tool schemas and arguments, as the template renders them.
    fn uses_ordered_chat(&self) -> bool {
        true
    }
    fn validate_response_format(format: &ResponseFormat) -> Result<(), String> {
        request_schema(format).map(|_| ())
    }
    fn request_validator(&self) -> RequestValidator {
        validator(self.tok.clone(), self.capacity(), self.decoded.clone())
    }
    fn after_turn(&mut self) -> bool {
        self.save_turn()
    }
    fn count_tokens(&mut self, p: &GenerateParams) -> Result<usize, String> {
        self.count_wire_tokens(p, None)
    }
    fn count_wire_tokens(&mut self, p: &GenerateParams, wire: Option<&WireChat>) -> Result<usize, String> {
        let image = |src: &str| self.decoded.take(src).map_or_else(|| load_image(src), Ok);
        request_prompt(&self.tok, p, wire, self.capacity(), &image).map(|prompt| prompt.ids.len())
    }
    fn generate_stream(
        &mut self,
        p: &GenerateParams,
        event: &mut dyn FnMut(StreamEvent) -> bool,
    ) -> Result<GenerateStats, String> {
        self.generate_wire_stream(p, None, event)
    }
    /// `event` reports a closed connection at every token and prefill chunk.
    fn generate_wire_stream(
        &mut self,
        p: &GenerateParams,
        wire: Option<&WireChat>,
        event: &mut dyn FnMut(StreamEvent) -> bool,
    ) -> Result<GenerateStats, String> {
        self.generate(p, wire, &super::sampling_params(p), &|| false, event)
            .map(|(_, stats)| stats)
    }
    fn generate_cancellable(
        &mut self,
        p: &GenerateParams,
        cancelled: &dyn Fn() -> bool,
        event: &mut dyn FnMut(StreamEvent) -> bool,
    ) -> Result<GenerateStats, String> {
        self.generate(p, None, &super::sampling_params(p), cancelled, event)
            .map(|(_, stats)| stats)
    }
    fn save_checkpoint(&mut self, req: &SaveCheckpointRequest) -> Result<SaveCheckpointResponse, CheckpointError> {
        self.track_pages();
        let Some(v2) = &mut self.v2_store else { return Err(CheckpointError::Unsupported) };
        let sampler = self.last_sampler.clone();
        let saved = v2.save(0, &mut self.engine, &mut self.v2_page_meta, sampler, req);
        self.track_pages();
        saved
    }
    /// See [`V2Cache::restore`] for checkpoints that only restore their context.
    fn restore_checkpoint(
        &mut self,
        req: &RestoreCheckpointRequest,
    ) -> Result<RestoreCheckpointResponse, CheckpointError> {
        if self.v2_store.is_none() {
            return Err(CheckpointError::Unsupported);
        }
        self.save_turn();
        self.track_pages();
        let Some(v2) = &mut self.v2_store else { return Err(CheckpointError::Unsupported) };
        let chunk = self.options.prefill_chunk;
        let restored = v2.restore(&mut self.engine, &mut self.v2_page_meta, req, chunk);
        let untouched = restored.is_err() && self.engine.resident() == self.v2_held;
        // The restore already updated the page table.
        self.v2_held = self.engine.resident().to_vec();
        let (response, sampler) = match restored {
            Ok(restored) => restored,
            Err(e) => {
                if !untouched {
                    self.last_sampler = None;
                }
                return Err(e);
            }
        };
        self.last_sampler = sampler;
        Ok(response)
    }
    fn list_checkpoints(&self) -> Result<Vec<CheckpointSummaryDto>, CheckpointError> {
        self.v2_store.as_ref().ok_or(CheckpointError::Unsupported)?.list()
    }
    fn verify_checkpoint(&self, selector: &CheckpointSelectorDto) -> Result<VerifyCheckpointResponse, CheckpointError> {
        self.v2_store.as_ref().ok_or(CheckpointError::Unsupported)?.verify(selector)
    }
    fn unpin_checkpoint(&mut self, selector: &CheckpointSelectorDto) -> Result<(), CheckpointError> {
        self.v2_store.as_mut().ok_or(CheckpointError::Unsupported)?.unpin(selector)
    }
}

/// Settings for `bare run --dump-dflash-features`.
#[derive(Clone, Debug)]
pub(super) struct DumpConfig {
    pub dir: PathBuf,
    pub shard_tokens: usize,
    pub top_k: usize,
    pub corpus: Option<PathBuf>,
}

impl DumpConfig {
    pub(super) fn validate(&self) -> Result<(), String> {
        if self.shard_tokens == 0 {
            return Err("--dump-shard-tokens must be at least 1".into());
        }
        if self.top_k > 202048 {
            return Err(format!(
                "--dump-top-k must be between 0 and 202048, got {}",
                self.top_k
            ));
        }
        Ok(())
    }
}

pub(super) fn dump_features(
    dir: &Path,
    options: MuseOptions,
    draft: Option<(PathBuf, usize)>,
    dump: DumpConfig,
    p: Option<GenerateParams>,
) -> Result<(), String> {
    dump.validate()?;
    if draft.is_none() {
        return Err(
            "--dump-dflash-features requires a DFlash-2 assistant (--drafter dflash2 or an assistant checkpoint path)"
                .into(),
        );
    }
    if let Some((path, _)) = &draft {
        if !path.join("config.json").is_file() {
            return Err(format!(
                "DFlash-2 assistant checkpoint not found at {} (pass --drafter <assistant_dir>)",
                path.display()
            ));
        }
    }
    let start = Instant::now();
    let Loaded { mut engine, tok, guard: _, identity: _ } =
        Loaded::new(dir, &options, &draft, 1)?;
    let load_ms = start.elapsed().as_secs_f64() * 1000.;
    let model_path = dir.display().to_string();
    let dump_start = Instant::now();
    let total = if let Some(corpus) = dump.corpus.clone() {
        let file =
            File::open(&corpus).map_err(|e| format!("{}: {e}", corpus.display()))?;
        let mut reader = BufReader::new(file);
        let cap = engine.max_seq_len();
        let mut line = 0u64;
        let mut next_sequence = || -> Result<Option<Vec<u32>>, String> {
            loop {
                let mut text = String::new();
                let read = reader
                    .read_line(&mut text)
                    .map_err(|e| format!("{}: {e}", corpus.display()))?;
                if read == 0 {
                    return Ok(None);
                }
                line += 1;
                let trimmed = text.trim();
                if trimmed.is_empty() {
                    continue;
                }
                let value: Value = serde_json::from_str(trimmed)
                    .map_err(|e| format!("{}:{line}: {e}", corpus.display()))?;
                let object = value.as_object().ok_or_else(|| {
                    format!("{}:{line}: expected a JSON object", corpus.display())
                })?;
                let has_text = object.contains_key("text");
                let has_ids = object.contains_key("token_ids");
                let ids = match (has_text, has_ids) {
                    (true, false) => {
                        let body = object["text"].as_str().ok_or_else(|| {
                            format!("{}:{line}: \"text\" must be a string", corpus.display())
                        })?;
                        tok.encode(body, false)
                            .map_err(|e| format!("{}:{line}: {e}", corpus.display()))?
                    }
                    (false, true) => {
                        let array = object["token_ids"].as_array().ok_or_else(|| {
                            format!("{}:{line}: \"token_ids\" must be an array", corpus.display())
                        })?;
                        let mut ids = Vec::with_capacity(array.len());
                        for value in array {
                            let id = value
                                .as_u64()
                                .filter(|&id| id < 202048)
                                .ok_or_else(|| {
                                    format!(
                                        "{}:{line}: invalid Muse Glimmer token id {value}",
                                        corpus.display()
                                    )
                                })?;
                            ids.push(id as u32);
                        }
                        ids
                    }
                    _ => {
                        return Err(format!(
                            "{}:{line}: expected exactly one of \"text\" or \"token_ids\"",
                            corpus.display()
                        ))
                    }
                };
                if ids.is_empty() {
                    return Err(format!("{}:{line}: empty sequence", corpus.display()));
                }
                if ids.len() > cap {
                    return Err(format!(
                        "{}:{line}: {} tokens exceeds max context {cap} (use --max-seq-len)",
                        corpus.display(),
                        ids.len()
                    ));
                }
                return Ok(Some(ids));
            }
        };
        engine.prefill_and_dump_dflash_features(
            &dump.dir,
            &mut next_sequence,
            dump.shard_tokens,
            dump.top_k,
            &model_path,
        )?
    } else {
        let p = p.ok_or("--dump-dflash-features requires a prompt or --dump-corpus")?;
        if !p.image_urls.is_empty() {
            return Err("--dump-dflash-features does not support --image".into());
        }
        let cap = engine.max_seq_len();
        let prompt = request_prompt(&tok, &p, None, cap, &load_image)?;
        if !prompt.images.is_empty() {
            return Err("--dump-dflash-features does not support images".into());
        }
        let mut once = Some(prompt.ids);
        let mut next_sequence = || -> Result<Option<Vec<u32>>, String> { Ok(once.take()) };
        engine.prefill_and_dump_dflash_features(
            &dump.dir,
            &mut next_sequence,
            dump.shard_tokens,
            dump.top_k,
            &model_path,
        )?
    };
    let dump_ms = dump_start.elapsed().as_secs_f64() * 1000.;
    let tok_s = if dump_ms > 0. {
        total as f64 / (dump_ms / 1000.)
    } else {
        0.
    };
    let shards = std::fs::read_dir(&dump.dir)
        .map(|entries| {
            entries
                .flatten()
                .filter(|entry| {
                    let name = entry.file_name();
                    let name = name.to_string_lossy();
                    name.starts_with("shard_") && name.ends_with(".dflash2")
                })
                .count()
        })
        .unwrap_or(0);
    println!(
        "=== BARE DFlash-2 Feature Dump (muse_glimmer) ===\nCold Load  : {load_ms:.1} ms\nOutput     : {}\nMode       : {}\nKV format  : {}\nTokens     : {total}\nShards     : {shards}\nDump       : {dump_ms:.1} ms ({tok_s:.2} tok/s)",
        dump.dir.display(),
        engine.exec_mode().as_str(),
        if engine.nvfp4_kv() { "nvfp4" } else { "bf16" },
    );
    Ok(())
}

/// Checkpoints that `bare run` starts from and leaves behind.
#[derive(Clone, Debug, Default)]
pub(super) struct RunCheckpoints {
    /// The tag of a pinned checkpoint to save after the reply, from which it can go on bit for bit.
    pub(super) save_checkpoint: Option<String>,
    /// `id:<n>` or a tag, as in `bare cache verify`. The prompt has to repeat the tokens of the
    /// checkpoint, like the next request of a chat. Otherwise it runs from the start.
    pub(super) restore_checkpoint: Option<String>,
}

impl RunCheckpoints {
    /// Find out before loading any weights if the checkpoints cannot work. Returns the one to
    /// restore.
    fn check(&self, options: &MuseOptions, p: &GenerateParams) -> Result<Option<CheckpointSelectorDto>, String> {
        if self.save_checkpoint.is_none() && self.restore_checkpoint.is_none() {
            return Ok(None);
        }
        if options.ssd_cache.is_none() {
            return Err("checkpoints require --ssd-cache-dir or BARE_SSD_CACHE_DIR".into());
        }
        let selector = |arg: &String| -> Result<_, String> {
            let selector = v2::selector_to_dto(crate::cache_v2_cli::parse_selector(arg)?.as_v2());
            v2::selector_from_dto(&selector).map_err(|e| e.to_string())?;
            Ok(selector)
        };
        if let Some(tag) = &self.save_checkpoint {
            validate_checkpoint_tag(tag).map_err(|e| e.to_string())?;
            if options.exec_mode != ExecMode::Exact {
                return Err("saving a checkpoint after the reply requires --mode exact".into());
            }
            let (_, choice) = request_tools(p)?;
            let forced = matches!(choice, MuseToolChoice::Required | MuseToolChoice::Named(_));
            if forced || request_schema(&p.response_format)?.is_some() {
                return Err("a constrained reply cannot be saved as a checkpoint".into());
            }
        }
        self.restore_checkpoint.as_ref().map(selector).transpose()
    }
}

pub(super) fn run(
    dir: &Path,
    options: MuseOptions,
    draft: Option<(PathBuf, usize)>,
    p: GenerateParams,
    sampling: &SamplingParams,
) -> Result<(), String> {
    run_with_checkpoints(dir, options, draft, p, sampling, RunCheckpoints::default())
}

pub(super) fn run_with_checkpoints(
    dir: &Path,
    mut options: MuseOptions,
    draft: Option<(PathBuf, usize)>,
    p: GenerateParams,
    sampling: &SamplingParams,
    checkpoints: RunCheckpoints,
) -> Result<(), String> {
    options.ssd_cache = options.ssd_cache.or_else(SsdCacheConfig::from_env);
    let selector = checkpoints.check(&options, &p)?;
    let start = Instant::now();
    let show_thinking = options.show_thinking;
    let mut backend = Backend::load(dir, String::new(), options, draft)?;
    let load = start.elapsed().as_secs_f64() * 1000.;
    if backend.v2_store.is_none() && (selector.is_some() || checkpoints.save_checkpoint.is_some()) {
        return Err("checkpoints are unavailable while another process uses the SSD cache directory".into());
    }
    let restored = match selector {
        Some(selector) => {
            let min_tier = CheckpointTierDto::KvRestore;
            let req = RestoreCheckpointRequest { selector, min_tier, allow_context_fallback: true };
            Some(backend.restore_checkpoint(&req).map_err(|e| e.to_string())?)
        }
        None => None,
    };
    let (mut output, mut reasoning) = (String::new(), String::new());
    let (gen, stats) = backend.generate(&p, None, sampling, &|| false, &mut |ev| {
        match ev {
            StreamEvent::Content(text) => output.push_str(&text),
            StreamEvent::Reasoning(text) => reasoning.push_str(&text),
            _ => {}
        }
        true
    })?;
    let saved = match checkpoints.save_checkpoint {
        Some(tag) => {
            let tier = CheckpointTierDto::BitwiseContinuation;
            let req = SaveCheckpointRequest { tag: Some(tag), tier, pin: true };
            Some(backend.save_checkpoint(&req).map_err(|e| e.to_string()))
        }
        None => None,
    };
    backend.save_turn();
    println!("=== BARE Inference (muse_glimmer) ===\nCold Load  : {load:.1} ms\nPrompt Toks: {} ({} cached)\nPrefill    : {:.1} ms\nDecode     : {} tokens in {:.1} ms ({:.2} tok/s)",stats.prompt_tokens,stats.cached_tokens,gen.prefill_ms,gen.token_ids.len(),gen.decode_ms,gen.decode_tok_s);
    if let Some(line) = draft_line(&stats) {
        println!("{line}");
    }
    if !p.is_chat {
        println!("Token IDs  : {:?}", gen.token_ids);
    }
    if show_thinking && !reasoning.is_empty() {
        println!("Reasoning  : {reasoning}");
    }
    if let Some(r) = &restored {
        let tokens = r.restored_tokens + r.reprefill_tokens;
        println!("Restored   : checkpoint {} ({:?}, {tokens} tokens)", r.id, r.tier);
        if stats.cached_tokens < tokens as usize {
            println!("             the prompt does not continue it, so the reply did not use all of it");
        }
    }
    println!("Output     : {output}");
    // The reply is worth printing even if this failed.
    if let Some(saved) = saved.transpose()? {
        let c = saved.checkpoint;
        println!("Saved      : checkpoint {} ({} tokens, {} bytes written)", c.id, c.committed_tokens, saved.written_bytes);
    }
    Ok(())
}

/// Draft statistics of `rounds` verified tiles with proposals. A tree of `M` rows proposes
/// `M - 1` tokens but can accept only one path, so the percentage falls as trees widen.
fn draft_stats(proposed: usize, accepted: usize, rounds: usize) -> GenerateStats {
    GenerateStats {
        accept_rate_pct: (proposed > 0).then(|| 100. * accepted as f64 / proposed as f64),
        mean_k: (rounds > 0).then(|| proposed as f64 / rounds as f64),
        accepted_per_round: (rounds > 0).then(|| accepted as f64 / rounds as f64),
        ..Default::default()
    }
}

/// The draft summary of `bare run`. `scripts/bench_muse.py` parses it up to `per round`.
fn draft_line(stats: &GenerateStats) -> Option<String> {
    let (rate, k) = (stats.accept_rate_pct?, stats.mean_k?);
    let mut line = format!("DFlash-2   : {rate:.1}% of drafts accepted, {k:.1} per round");
    if let Some(acc) = stats.accepted_per_round {
        line.push_str(&format!(", {acc:.2} accepted/round"));
    }
    Some(line)
}

pub(super) fn bench(
    dir: &Path,
    mut options: MuseOptions,
    draft: Option<(PathBuf, usize)>,
    p: GenerateParams,
    opts: BenchOptions<'_>,
) -> Result<String, String> {
    // Drives the engine directly, so it has no use for the lock on the store.
    options.ssd_cache = None;
    let start = Instant::now();
    let label = draft.as_ref().map(|(_, steps)| {
        if *steps == 0 {
            "DFlash2 tree"
        } else {
            "DFlash2"
        }
    });
    let mut backend = Backend::load(dir, String::new(), options, draft)?;
    let load = start.elapsed().as_secs_f64() * 1000.;
    let ids = request_prompt(&backend.tok, &p, None, backend.capacity(), &load_image)?.ids;
    let json_out = opts.json_out.map(str::to_owned);
    let report = bench_engine(
        dir,
        &mut backend.engine,
        &ids,
        load,
        opts,
        label,
        |engine, _| {
            let (proposed, accepted) = engine.dflash2_counts();
            (proposed, accepted, engine.dflash2_rounds(), None)
        },
    )?;
    // `bench_engine` is shared with Qwen3.5, so add the Muse-specific
    // execution provenance here instead of changing the shared reporter.
    let mode = backend.options.exec_mode;
    let execution = backend.execution_label();
    let report = with_execution(report, &execution, mode);
    if let Some(path) = json_out {
        let text = std::fs::read_to_string(&path)
            .map_err(|e| format!("{}: {e}", path.clone()))?;
        let mut value: serde_json::Value =
            serde_json::from_str(text.trim()).map_err(|e| format!("{path}: {e}"))?;
        set_execution(&mut value, &execution, mode);
        std::fs::write(&path, serde_json::to_string_pretty(&value).unwrap_or_default() + "\n")
            .map_err(|e| format!("{}: {e}", path))?;
    }
    Ok(report)
}

fn set_execution(value: &mut serde_json::Value, label: &str, mode: ExecMode) {
    value["execution_mode"] = json!(mode.as_str());
    value["execution"] = json!({
        "mode": mode.as_str(),
        "dense": "nvfp4",
        "reordered_ops": reordered_ops(mode),
        "label": label,
    });
}

fn with_execution(report: String, label: &str, mode: ExecMode) -> String {
    const PREFIX: &str = "BARE_BENCH_JSON ";
    let mut out = String::new();
    for line in report.lines() {
        if let Some(raw) = line.strip_prefix(PREFIX) {
            if let Ok(mut value) = serde_json::from_str::<serde_json::Value>(raw) {
                set_execution(&mut value, label, mode);
                out.push_str(PREFIX);
                out.push_str(&value.to_string());
                out.push('\n');
                continue;
            }
        }
        out.push_str(line);
        out.push('\n');
    }
    out
}

#[cfg(test)]
mod tests;

#[cfg(test)]
mod verify_width_tests {
    use super::*;

    fn strings(args: &[&str]) -> Vec<String> {
        args.iter().map(|s| s.to_string()).collect()
    }

    #[test]
    fn verify_width_takes_four_values_and_overrides_the_environment() {
        for width in [16, 32, 48, 64] {
            let mut options = MuseOptions::default();
            let mut i = 0;
            let args = strings(&["--verify-width", &width.to_string(), "next"]);
            assert!(options.parse_flag(&args, &mut i).unwrap());
            assert_eq!((options.verify_width, i), (Some(width), 1));
        }
        for bad in [&["--verify-width"][..], &["--verify-width", "24"], &["--verify-width", "x"]] {
            let error = MuseOptions::default().parse_flag(&strings(bad), &mut 0).unwrap_err();
            assert!(error.contains("--verify-width must be 16, 32, 48 or 64"), "{error}");
        }
        assert_eq!(resolve_verify_width(Some(16), Some("64")), Ok(Some(16)));
        assert_eq!(resolve_verify_width(None, Some("64")), Ok(Some(64)));
        assert_eq!(resolve_verify_width(None, Some(" ")), Ok(None));
        assert_eq!(resolve_verify_width(None, None), Ok(None));
        assert!(resolve_verify_width(None, Some("7")).unwrap_err().contains(VERIFY_WIDTH_ENV));
    }

    #[test]
    fn muse_prefix_token_cache_hits_evicts_and_misses_on_one_byte() {
        let mut cache = MusePrefixTokenCache::default();
        let key = MusePrefixTokenCacheKey {
            json: br#"[{"role":"system","content":"A"}]"#.to_vec(),
            options: br#"{"reasoning_effort":"high"}"#.to_vec(),
        };
        cache.put(key.clone(), vec![1, 2, 3]);
        assert_eq!(cache.get(&key), Some(vec![1, 2, 3]));
        let mut json = key.json.clone();
        json[2] ^= 1;
        assert_eq!(
            cache.get(&MusePrefixTokenCacheKey {
                json,
                options: key.options.clone()
            }),
            None
        );
        let mut options = key.options.clone();
        options[2] ^= 1;
        assert_eq!(
            cache.get(&MusePrefixTokenCacheKey {
                json: key.json.clone(),
                options
            }),
            None
        );
        for i in 0..MUSE_PREFIX_TOKEN_CACHE_CAP {
            cache.put(
                MusePrefixTokenCacheKey {
                    json: format!("k{i}").into_bytes(),
                    options: b"{}".to_vec(),
                },
                vec![i as u32],
            );
        }
        assert_eq!(cache.len(), MUSE_PREFIX_TOKEN_CACHE_CAP);
        assert_eq!(cache.get(&key), None);
    }

    #[test]
    fn the_codrafter_is_off_unless_a_flag_or_the_environment_selects_it() {
        let parse = |args: &[&str]| {
            let (args, mut options, mut i) = (strings(args), MuseOptions::default(), 0);
            while i < args.len() {
                assert!(options.parse_flag(&args, &mut i).unwrap());
                i += 1;
            }
            options
        };
        // The second answer is with files from `BARE_WORKSPACE_INDEX`.
        for (args, on) in [
            (&[][..], [false, true]),
            (&["--codrafter"], [true, true]),
            (&["--codrafter-calib"], [true, true]),
            (&["--codrafter", "--codrafter-calib", "--workspace-index", "/"], [true, true]),
            (&["--no-codrafter"], [false, false]),
        ] {
            let options = parse(args);
            options.validate().unwrap();
            assert_eq!([false, true].map(|files| options.codrafts(files)), on, "{args:?}");
        }
        let options = parse(&["--workspace-index", "/"]);
        assert!(options.codrafts(!options.codrafter.roots().unwrap().is_empty()));
        for flags in [&["--codrafter"][..], &["--codrafter-calib"], &["--workspace-index", "/"]] {
            let error = parse(&[&["--no-codrafter"], flags].concat()).validate().unwrap_err();
            assert_eq!(error, format!("--no-codrafter cannot be combined with {}", flags[0]));
        }
    }

    #[test]
    fn the_draft_head_is_full_unless_a_shortlist_is_requested() {
        for (args, rows) in [
            (&[][..], None),
            (&["--shortlist-len", "131072"], Some(131_072)),
            (&["--no-shortlist"], None),
            (&["--shortlist-len", "131072", "--no-shortlist"], None),
        ] {
            let args = strings(args);
            // `run` and `bench` parse `ShortlistFlags`; `chat` and `serve` parse `EngineOptions`.
            let mut flags = crate::ShortlistFlags::default();
            let mut engine = crate::EngineOptions::default();
            let (mut i, mut j) = (0, 0);
            while i < args.len() {
                assert!(flags.parse_flag(&args, &mut i).unwrap());
                assert!(engine.parse_flag(&args, &mut j).unwrap());
                (i, j) = (i + 1, j + 1);
            }
            for (shortlist_len, no_shortlist) in
                [(flags.len, flags.disabled), (engine.shortlist_len, engine.no_shortlist)]
            {
                let options = MuseOptions { shortlist_len, no_shortlist, ..MuseOptions::default() };
                assert_eq!(options.shortlist_rows(), rows, "{args:?}");
            }
        }
    }

    #[test]
    fn other_models_reject_muse_drafting_flags_on_every_route() {
        let dir = std::env::temp_dir().join(format!("bare-verify-width-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("config.json"), r#"{"model_type":"qwen3_5"}"#).unwrap();
        let routes = [
            crate::run_inference as fn(&[String]) -> Result<(), String>,
            crate::run_bench,
            crate::run_serve,
            crate::chat_cli::run,
        ];
        for route in routes {
            for flags in [&["--verify-width", "32"][..], &["--codrafter"], &["--no-codrafter"], &["--codrafter-calib"]] {
                let args = strings(&[&[dir.to_str().unwrap()], flags].concat());
                assert_eq!(route(&args).unwrap_err(), format!("{} requires Muse Glimmer", flags[0]));
            }
        }
        std::fs::remove_dir_all(dir).unwrap();
    }
}
