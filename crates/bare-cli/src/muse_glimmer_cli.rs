//! CLI and server routes for the official Muse Glimmer 1.5 ModelOpt checkpoint.
use std::{
    fs::File,
    io::{BufRead, BufReader},
    path::{Path, PathBuf},
    sync::{atomic::AtomicUsize, Arc, Mutex},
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
        cache::{LanePlan, MuseCacheIdentity, MusePrefixCache},
        guide::MuseGuide,
        protocol::{
            declared_tool_names, render_chat_json, MuseStreamEvent, MuseStreamParser, MuseToolChoice, START_ID,
        },
        vision::{data_uri, expand_images, MuseGlimmerImageProcessor, MuseGlimmerVisionEncoder, Patches},
        MuseAdapter, VisualRows,
    },
    prefix_cache::{ssd_cache::SsdCacheConfig, PrefixPick},
    startup::{self, Event, Step},
    structured::{Schema, TokenVocabulary},
    xray::Tap,
    BareModelEngine, BareTokenizer, ExecMode, GenOutput, MuseGlimmerBinding, MuseGlimmerConfig, MuseGlimmerEngine,
    SamplingParams, MUSE_FAST_OPS,
};
use bare_runtime::mem_guard::{MemoryGuard, MemoryGuardConfig, GIB};
use bare_server::{
    GenerateParams, GenerateStats, InferenceBackend, RequestValidator, ResponseFormat, StreamEvent, WireChat,
};
use serde_json::{json, Value};

mod multilane;
pub(super) use multilane::MultiLaneBackend;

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
        options.ssd_cache = opts.ssd_config()?;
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
        let rendered = render_chat_json(&messages_json(p, wire)?, &options)?;
        let images = p.image_urls.iter().map(|src| image(src)).collect::<Result<Vec<_>, _>>()?;
        let (ids, starts) = expand_images(&tok.encode(&rendered, false)?, &images)?;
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
    /// The last turn is not on SSD yet. True if it contains reasoning.
    unsaved: Option<bool>,
    tap: Tap,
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
        let cache = MusePrefixCache::new(slots, &engine, &guard, identity, options.ssd_cache.clone())?;
        Ok(Self {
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
            unsaved: None,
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

    /// Store the last turn on SSD, if that is enabled.
    fn save_turn(&mut self) -> bool {
        let Some(reasoning) = self.unsaved.take() else { return false };
        self.cache.finish_turn(&mut self.engine, reasoning).unwrap_or_else(|e| {
            eprintln!("[muse-prefix-cache] SSD spill failed: {e}");
            false
        })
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
        let pick = self.cache.prepare(&mut self.engine, &ids)?;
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
        let replied = Replied::generate(
            &mut self.engine, &self.tok, &ids, first, p, sampling, guide.as_mut(), (tools, choice),
            &self.tap, cancelled, event, started,
        )?;
        self.unsaved = Some(replied.reasoning);
        let (gen, reply) = replied.result?;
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
    reasoning: bool,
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
            return Ok(Self { reasoning, result: Err(e) });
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
        Ok(Self { reasoning, result: Ok((gen, stats)) })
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

pub(super) fn run(
    dir: &Path,
    options: MuseOptions,
    draft: Option<(PathBuf, usize)>,
    p: GenerateParams,
    sampling: &SamplingParams,
) -> Result<(), String> {
    let start = Instant::now();
    let show_thinking = options.show_thinking;
    let mut backend = Backend::load(dir, String::new(), options, draft)?;
    let load = start.elapsed().as_secs_f64() * 1000.;
    let (mut output, mut reasoning) = (String::new(), String::new());
    let (gen, stats) = backend.generate(&p, None, sampling, &|| false, &mut |ev| {
        match ev {
            StreamEvent::Content(text) => output.push_str(&text),
            StreamEvent::Reasoning(text) => reasoning.push_str(&text),
            _ => {}
        }
        true
    })?;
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
    println!("Output     : {output}");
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
    options: MuseOptions,
    draft: Option<(PathBuf, usize)>,
    p: GenerateParams,
    opts: BenchOptions<'_>,
) -> Result<String, String> {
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
