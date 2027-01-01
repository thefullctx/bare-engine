//! End-to-end Qwen4 CLI: engine loading, DFlash2 speculative decoding, 64K draft
//! shortlist, SuffixLookup, structured output, prefix-cache-assisted serving and
//! benchmark instrumentation.

use bare_model::startup::{self, Event as LoadEvent, Step};
use std::path::{Path, PathBuf};
use std::sync::{
    atomic::{AtomicU64, AtomicUsize, Ordering},
    Arc, Mutex,
};
use std::time::Instant;

use bare_model::engine::QWEN4_MAX_PREFILL_B;
use bare_model::prefix_cache::ssd_cache::SsdCacheConfig;
use bare_model::qwen4_batch::{
    dispatch_qwen4, prompt_plan, PromptPlan, Qwen4ServeJob, Qwen4ServeRequest, Qwen4ServingBackend,
    Qwen4ServingEvent, Qwen4ServingStats,
};
use bare_model::qwen4_config::{drafter_dir_for, MULTIMODAL_REJECT_MESSAGE};
use bare_model::qwen4_engine::{
    dflash2_live_window_start, ExpertMode, Qwen4Engine, Qwen4Startup, Qwen4TapMode,
};
use bare_model::qwen4_protocol::{ChatOptions, ChatValue, Qwen4ReasoningCounter};
use bare_model::qwen4_spec::{
    generate_dflash2_sampled_with_lookup, generate_dflash2_stream,
    generate_dflash2_structured_stream, DflashOutput, SpecOptions,
};
use bare_model::structured::{Schema, StructuredEvent, StructuredSampler, TokenVocabulary};
use bare_model::xray::Tap;
use bare_model::{
    checkpoint_fingerprint, generate_stream, generate_stream_after, inspect_lora_dir,
    AdapterFingerprint, BareModelEngine, DFlash2Config, DFlash2Engine, DraftShortlist,
    GenOutput, InklingEngine, LoraAdapterInfo, LoraAdapterSpec, Qwen4CacheMetadata,
    Qwen4CacheUse, Qwen4ChatEncoder, Qwen4Config, Qwen4PrefixCache,
    Qwen4StreamEvent, Qwen4StreamParser, Qwen4Tokenizer, SamplingParams, SpecTargetEngine,
    SuffixLookup,
};
use bare_runtime::mem_guard::{HostMemInfo, MemoryGuard, MemoryGuardConfig, GIB};
use bare_server::{
    BatchInferenceBackend, BatchRequest, GenerateParams, GenerateStats, InferenceBackend,
    ResponseFormat, ServedModelInfo, StreamEvent, WireChat, MODEL_NOT_FOUND_PREFIX,
};
use serde_json::Value;

use crate::xray_tap::Tracer;

pub(crate) const DEFAULT_PREFIX_CACHE_RAM_PERCENT: u8 = 95;

/// Default advertised context for a Qwen4 lane.
pub const DEFAULT_QWEN4_CONTEXT: usize = 262_144;
/// Hard architectural cap (`max_position_embeddings`).
pub const MAX_QWEN4_CONTEXT: usize = 1_048_576;
/// Default draft-shortlist size (64K rows).
pub const DEFAULT_SHORTLIST_LEN: usize = 65_536;
/// Default DFlash2 draft steps.
pub const DEFAULT_DRAFT_STEPS: usize = 4;

// ---------------------------------------------------------------------------------------
// Shared LoRA CLI contract (used by inspect / run / bench / chat / serve)
// ---------------------------------------------------------------------------------------

/// Raw, repeatable `--lora` flags plus their modifiers.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct LoraFlags {
    pub specs: Vec<String>,
    pub default: Option<String>,
    pub scale: Option<f32>,
    pub merge: bool,
}

impl LoraFlags {
    /// Consumes one LoRA flag. Returns `Ok(false)` for unrelated arguments.
    pub fn parse_flag(&mut self, args: &[String], i: &mut usize) -> Result<bool, String> {
        match args[*i].as_str() {
            "--lora" => {
                self.specs.push(crate::parse_str_flag(args, i, "--lora")?);
            }
            "--default-lora" => {
                self.default = Some(crate::parse_str_flag(args, i, "--default-lora")?);
            }
            "--lora-scale" => {
                let scale = crate::parse_f32_flag(args, i, "--lora-scale")?;
                if !scale.is_finite() {
                    return Err(String::from("--lora-scale must be finite"));
                }
                self.scale = Some(scale);
            }
            "--lora-merge" => self.merge = true,
            _ => return Ok(false),
        }
        Ok(true)
    }
}

/// Resolved adapter specs ready for `load_lora_adapters`.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct LoraCliConfig {
    pub specs: Vec<LoraAdapterSpec>,
    pub infos: Vec<LoraAdapterInfo>,
    pub default_name: Option<String>,
    pub scale: f32,
    pub merge: bool,
}

impl LoraCliConfig {
    /// Validates names and adapter files. `auto_default` makes the first adapter the
    /// default for `run` / `bench` / direct `chat`; `serve` keeps base as default.
    pub fn build(flags: &LoraFlags, auto_default: bool) -> Result<Self, String> {
        let scale = flags.scale.unwrap_or(1.0);
        if !scale.is_finite() {
            return Err(String::from("--lora-scale must be finite"));
        }
        let mut specs = Vec::new();
        let mut seen: Vec<String> = Vec::new();
        for raw in &flags.specs {
            let (name, spec) = parse_lora_name(raw)?;
            if seen.contains(&name) {
                return Err(format!("duplicate LoRA name {name:?}"));
            }
            seen.push(name.clone());
            specs.push(LoraAdapterSpec {
                name,
                dir: resolve_lora_dir(&spec)?,
                scale,
            });
        }
        if let Some(def) = &flags.default {
            if !seen.contains(def) {
                return Err(format!("--default-lora {def:?} is not one of the --lora specs"));
            }
        }
        let default_name = flags
            .default
            .clone()
            .or_else(|| (auto_default || flags.merge).then(|| specs.first().map(|s| s.name.clone())).flatten());
        if flags.merge && specs.len() != 1 {
            return Err(format!(
                "--lora-merge requires exactly one --lora adapter, got {}",
                specs.len()
            ));
        }
        if flags.merge && default_name.as_deref().is_some_and(|name| name != specs[0].name) {
            return Err(format!(
                "--default-lora {:?} disagrees with the single --lora-merge adapter {:?}",
                default_name.as_deref().unwrap(),
                specs[0].name
            ));
        }
        let infos = specs
            .iter()
            .map(|s| inspect_lora_dir(&s.dir, &s.name, s.scale))
            .collect::<Result<Vec<_>, _>>()?;
        Ok(Self { specs, infos, default_name, scale, merge: flags.merge })
    }

    pub fn default_name(&self) -> Option<&str> {
        self.default_name.as_deref()
    }

    pub fn summary(&self) -> String {
        if self.infos.is_empty() {
            return String::from("none");
        }
        self.infos
            .iter()
            .map(|i| format!("{}={:.2}", i.name, i.user_scale))
            .collect::<Vec<_>>()
            .join(", ")
    }
}

/// Split `[name=]path_or_hf_repo` and validate the explicit name.
pub fn parse_lora_name(value: &str) -> Result<(String, String), String> {
    let (name, spec) = match value.split_once('=') {
        Some((name, spec)) => {
            if name.is_empty() || spec.is_empty() {
                return Err(format!("invalid --lora {value:?}: expected [name=]path_or_hf_repo"));
            }
            (name.to_owned(), spec.to_owned())
        }
        None => {
            let path = std::path::Path::new(value);
            let basename = value.rsplit('/').next().unwrap_or(value);
            let name = path
                .file_stem()
                .and_then(|s| s.to_str())
                .filter(|s| !s.is_empty())
                .unwrap_or(basename)
                .to_owned();
            (name, value.to_owned())
        }
    };
    if name.chars().any(char::is_whitespace) {
        return Err(format!("LoRA name {name:?} must not contain whitespace"));
    }
    if name == "base" {
        return Err(String::from("LoRA name \"base\" is reserved for the unadapted model"));
    }
    Ok((name, spec))
}

fn lora_files(dir: &std::path::Path) -> bool {
    dir.join("adapter_config.json").is_file()
        && dir.join("adapter_model.safetensors").is_file()
}

/// Resolve a local adapter dir, a cached HF repo, or download the two PEFT files.
pub fn resolve_lora_dir(spec: &str) -> Result<PathBuf, String> {
    let local = Path::new(spec);
    if local.is_dir() {
        if !lora_files(local) {
            return Err(format!(
                "{} is missing adapter_config.json or adapter_model.safetensors",
                local.display()
            ));
        }
        return Ok(local.to_path_buf());
    }
    let looks_like_repo = !spec.starts_with('/') && !spec.starts_with('.') && spec.matches('/').count() == 1;
    if !looks_like_repo {
        return Err(format!("LoRA directory not found: {spec}"));
    }
    let slug = spec.replace('/', "--");
    let home = PathBuf::from(std::env::var("HOME").unwrap_or_else(|_| String::from("/root")));
    let bare_dir = home.join(".cache/bare/loras").join(&slug);
    if lora_files(&bare_dir) {
        return Ok(bare_dir);
    }
    let snapshots = home.join(".cache/huggingface/hub").join(format!("models--{slug}")).join("snapshots");
    if let Ok(entries) = std::fs::read_dir(&snapshots) {
        for entry in entries.flatten() {
            if lora_files(&entry.path()) {
                return Ok(entry.path());
            }
        }
    }
    if std::env::var_os("HF_HUB_OFFLINE").is_some_and(|v| !v.is_empty()) {
        return Err(format!(
            "LoRA {spec} is not cached and HF_HUB_OFFLINE is set (looked in {} and {})",
            bare_dir.display(),
            snapshots.display()
        ));
    }
    std::fs::create_dir_all(&bare_dir)
        .map_err(|e| format!("{}: {e}", bare_dir.display()))?;
    for file in ["adapter_config.json", "adapter_model.safetensors"] {
        crate::download_hf_file(spec, &bare_dir, file)?;
    }
    Ok(bare_dir)
}

/// 32 lowercase hex characters for an adapter fingerprint.
pub fn adapter_hex(fp: &AdapterFingerprint) -> String {
    fp.iter().map(|b| format!("{b:02x}")).collect()
}

fn unadapted_base(cfg: &LoraCliConfig, base_id: &str) -> Result<(Option<String>, String), String> {
    if cfg.merge {
        Err(format!(
            "{MODEL_NOT_FOUND_PREFIX} unadapted base model unavailable under --lora-merge"
        ))
    } else {
        Ok((None, base_id.to_owned()))
    }
}

/// Resolve a request's `"model"` field to `(active adapter, echoed model id)`.
pub fn resolve_lora_request(
    base_id: &str,
    requested: Option<&str>,
    cfg: &LoraCliConfig,
) -> Result<(Option<String>, String), String> {
    let req = requested.map(str::trim).filter(|s| !s.is_empty());
    if cfg.specs.is_empty() {
        // Wave 1 preserves the permissive base-only behavior.
        return Ok((None, req.unwrap_or(base_id).to_owned()));
    }
    let base_tag = format!("{base_id}:base");
    let default_route = |explicit_base: bool| match cfg.default_name() {
        Some(def) => Ok((
            Some(def.to_owned()),
            if explicit_base { base_id.to_owned() } else { def.to_owned() },
        )),
        None => Ok((None, base_id.to_owned())),
    };
    match req {
        None => default_route(false),
        Some(s) if s == base_id => default_route(true),
        Some("base") => unadapted_base(cfg, base_id),
        Some(s) if s == base_tag => unadapted_base(cfg, base_id),
        Some(s) => {
            let name = s.strip_prefix(&format!("{base_id}:")).unwrap_or(s);
            if cfg.specs.iter().any(|spec| spec.name == name) {
                Ok((Some(name.to_owned()), s.to_owned()))
            } else {
                Err(format!(
                    "{MODEL_NOT_FOUND_PREFIX} unknown model or LoRA adapter {requested:?}"
                ))
            }
        }
    }
}

/// Base model + one entry per loaded adapter for `GET /v1/models`.
pub fn listed_lora_models(base_id: &str, cfg: &LoraCliConfig) -> Vec<ServedModelInfo> {
    let mut out = vec![ServedModelInfo {
        id: base_id.to_owned(),
        root: None,
        parent: None,
    }];
    for info in &cfg.infos {
        out.push(ServedModelInfo {
            id: info.name.clone(),
            root: Some(info.dir.display().to_string()),
            parent: Some(base_id.to_owned()),
        });
    }
    out
}

/// Both engines expose the same Wave 1 LoRA interface.
pub trait LoraCapableEngine {
    fn select_lora(&mut self, name: Option<&str>) -> Result<AdapterFingerprint, String>;
}

impl LoraCapableEngine for Qwen4Engine {
    fn select_lora(&mut self, name: Option<&str>) -> Result<AdapterFingerprint, String> {
        Qwen4Engine::select_lora(self, name)
    }
}

impl LoraCapableEngine for InklingEngine {
    fn select_lora(&mut self, name: Option<&str>) -> Result<AdapterFingerprint, String> {
        InklingEngine::select_lora(self, name)
    }
}

/// Calls `select_lora` (`< 3 µs` device table swap, 0 graph recapture) and scopes the prefix cache.
pub fn activate_lora<E: LoraCapableEngine>(
    engine: &mut E,
    _cfg: &LoraCliConfig,
    name: Option<&str>,
    mut scope_cache: impl FnMut(AdapterFingerprint, Option<&str>),
) -> Result<AdapterFingerprint, String> {
    let fp = engine.select_lora(name)?;
    scope_cache(fp, name);
    Ok(fp)
}

/// Parsed Qwen4-specific options shared by the four inference commands.
#[derive(Debug, Clone, PartialEq)]
pub struct Qwen4CliOptions {
    pub fp8_dense: bool,
    /// EXACT (default) or FAST; reported on every bench line and HTTP response.
    pub exec_mode: bare_model::ExecMode,
    pub use_spec: bool,
    pub drafter: Option<PathBuf>,
    pub max_seq_len: Option<usize>,
    pub lanes: usize,
    pub max_mem_gb: Option<u64>,
    pub reasoning_effort: Option<String>,
    pub shortlist_len: usize,
    pub no_shortlist: bool,
    pub json_schema: Option<String>,
    pub system: Option<String>,
    pub warmup: usize,
    pub iters: usize,
    pub draft_steps: usize,
    pub ssd_cache: Option<SsdCacheConfig>,
    pub save_checkpoint: Option<String>,
    pub restore_checkpoint: Option<String>,
    /// Parsed `--lora` flags; resolved to concrete specs at engine load time.
    pub lora_flags: LoraFlags,
    /// Optional OS reserve override (useful for constrained smoke-test hosts).
    pub os_reserve_gb: Option<u64>,
}

impl Default for Qwen4CliOptions {
    fn default() -> Self {
        Self {
            fp8_dense: false,
            exec_mode: bare_model::ExecMode::Exact,
            use_spec: false,
            drafter: None,
            max_seq_len: None,
            lanes: 1,
            max_mem_gb: None,
            reasoning_effort: None,
            shortlist_len: DEFAULT_SHORTLIST_LEN,
            no_shortlist: false,
            json_schema: None,
            system: None,
            warmup: 0,
            iters: 1,
            draft_steps: DEFAULT_DRAFT_STEPS,
            ssd_cache: None,
            save_checkpoint: None,
            restore_checkpoint: None,
            lora_flags: LoraFlags::default(),
            os_reserve_gb: None,
        }
    }
}

impl Qwen4CliOptions {
    pub fn new() -> Self {
        Self::default()
    }
}

/// `--spec` without `--drafter <path>` uses `<model_dir>/Dflash2` when present.
pub fn resolve_drafter_dir(model_dir: &Path, opts: &Qwen4CliOptions) -> Result<Option<PathBuf>, String> {
    if let Some(path) = &opts.drafter {
        if !path.join("config.json").is_file() || !path.join("model.safetensors").is_file() {
            return Err(format!(
                "DFlash2 directory {} missing config.json or model.safetensors",
                path.display()
            ));
        }
        return Ok(Some(path.clone()));
    }
    if !opts.use_spec {
        return Ok(None);
    }
    let default = drafter_dir_for(model_dir);
    if default.join("config.json").is_file() && default.join("model.safetensors").is_file() {
        Ok(Some(default))
    } else {
        Err(format!(
            "Qwen4 --spec needs --drafter <path>; {} has no bundled DFlash2 checkpoint",
            model_dir.display()
        ))
    }
}

fn has_tokenizer(dir: &Path) -> bool {
    [
        "tokenizer.json",
        "tokenizer-compat/tokenizer.json",
        "tiktoken.model",
    ]
    .iter()
    .any(|name| dir.join(name).is_file())
}

pub fn draft_bytes(dir: &Path, cfg: &Qwen4Config, opts: &Qwen4CliOptions) -> Result<u64, String> {
    let Some(draft) = resolve_drafter_dir(dir, opts)? else {
        return Ok(0);
    };
    let shortlist = if opts.no_shortlist || !has_tokenizer(dir) {
        0
    } else {
        opts.shortlist_len.min(cfg.vocab_size)
    };
    let context = opts
        .max_seq_len
        .unwrap_or(DEFAULT_QWEN4_CONTEXT)
        .min(cfg.max_position_embeddings);
    bare_model::qwen4_engine::Qwen4Startup::draft_reservation(
        &draft,
        cfg,
        context,
        opts.fp8_dense,
        shortlist,
        opts.lanes,
    )
}

/// Dynamic context sizing checked against the Qwen4 memory budget.
pub fn plan_max_seq_len(
    dir: &Path,
    cfg: &Qwen4Config,
    opts: &Qwen4CliOptions,
    guard: &MemoryGuard,
) -> Result<usize, String> {
    let weights = bare_model::Qwen4Weights::planned_gpu_bytes(dir, cfg, opts.fp8_dense)?;
    let drafter = draft_bytes(dir, cfg, opts)?;
    let budget = guard.compute_budget(weights).map_err(|e| e.to_string())?;
    let plan = cfg.state_layout().budget(
        budget.hard_ceiling_bytes + budget.os_reserve_bytes,
        budget.os_reserve_bytes,
        weights,
        drafter,
        opts.lanes.max(1),
    );
    let requested = opts.max_seq_len.unwrap_or(DEFAULT_QWEN4_CONTEXT);
    if bare_cuda::vmm::vmm_disabled_by_env() {
        return check_context(plan, requested, cfg.max_position_embeddings);
    }
    let fixed_non_kv_bytes = plan
        .weights_bytes
        .saturating_add(plan.drafter_bytes)
        .saturating_add(plan.fixed_state_bytes);
    let (cap, warning) = check_context_with_vmm(
        plan,
        requested,
        cfg.max_position_embeddings,
        true,
        budget.hard_ceiling_bytes,
        fixed_non_kv_bytes,
    )?;
    if let Some(warning) = warning {
        eprintln!("{warning}");
    }
    Ok(cap)
}

fn check_context(
    budget: bare_runtime::mem_guard::Qwen4MemoryBudget,
    requested: usize,
    architecturally_supported: usize,
) -> Result<usize, String> {
    check_context_with_vmm(budget, requested, architecturally_supported, false, 0, 0).map(|(cap, _)| cap)
}

/// Startup context admission. Eager (`BARE_DISABLE_VMM=1`) keeps the physical
/// `max_context_tokens` cap; CUDA VMM admits a larger virtual reservation when
/// weights, drafter, and fixed non-KV state still fit the hard ceiling.
fn check_context_with_vmm(
    budget: bare_runtime::mem_guard::Qwen4MemoryBudget,
    requested: usize,
    architecturally_supported: usize,
    vmm_enabled: bool,
    hard_ceiling_bytes: u64,
    fixed_non_kv_bytes: u64,
) -> Result<(usize, Option<String>), String> {
    if requested == 0 {
        return Err(String::from("--max-seq-len must be > 0"));
    }
    if requested > DEFAULT_QWEN4_CONTEXT && requested > MAX_QWEN4_CONTEXT.min(architecturally_supported) {
        return Err(format!("--max-seq-len {requested} exceeds the Qwen4 model context limit"));
    }
    let cap = requested.min(MAX_QWEN4_CONTEXT).min(architecturally_supported.max(1));
    if !vmm_enabled {
        if cap > budget.max_context_tokens {
            return Err(format!(
                "--max-seq-len {cap} exceeds the Qwen4 memory budget of {} tokens ({} lanes, {:.2} GiB weights); choose a smaller context or --max-mem-gb",
                budget.max_context_tokens,
                budget.lanes,
                budget.weights_bytes as f64 / GIB as f64
            ));
        }
        return Ok((cap, None));
    }
    if fixed_non_kv_bytes > hard_ceiling_bytes {
        return Err(format!(
            "Qwen4 fixed non-KV state ({:.2} GiB) exceeds the memory ceiling ({:.2} GiB); CUDA VMM cannot admit this reservation",
            fixed_non_kv_bytes as f64 / GIB as f64,
            hard_ceiling_bytes as f64 / GIB as f64
        ));
    }
    let warning = (cap > budget.max_context_tokens).then(|| {
        format!(
            "CUDA VMM demand-paging admits --max-seq-len {cap} as a virtual reservation (eager budget {} tokens); live physical headroom is enforced at runtime via VmmBudgetTracker",
            budget.max_context_tokens
        )
    });
    Ok((cap, warning))
}

fn vmm_metrics_snapshot(
    stats: bare_cuda::vmm::VmmSlabStats,
    denied_total: u64,
) -> bare_server::VmmMetricsSnapshot {
    bare_server::VmmMetricsSnapshot {
        reserved_virtual_bytes: stats.reserved_bytes as u64,
        committed_physical_bytes: stats.committed_bytes as u64,
        peak_committed_bytes: stats.peak_committed_bytes as u64,
        denied_total,
    }
}

/// Accepts both the discrete Qwen4 names and the server's numeric reasoning values.
pub fn normalize_reasoning_effort(value: &str) -> Result<&'static str, String> {
    match value.trim().to_ascii_lowercase().as_str() {
        "off" => Ok("off"),
        "low" => Ok("low"),
        "high" => Ok("high"),
        "xhigh" => Ok("xhigh"),
        other => match other.parse::<f32>() {
            Ok(v) if v <= 0.0 => Ok("off"),
            Ok(v) if v <= 0.2 => Ok("low"),
            Ok(v) if v == 0.8 || v >= 0.95 => Ok("xhigh"),
            Ok(_) => Ok("high"),
            Err(_) => Err(format!(
                "--reasoning-effort must be off|low|high|xhigh or a number, got {value:?}"
            )),
        },
    }
}

// ---------------------------------------------------------------------------------------
// Tokenisation (with a byte-level fallback for synthetic checkpoints)
// ---------------------------------------------------------------------------------------

enum Qwen4Text {
    Real(Box<Qwen4Tokenizer>),
    Byte { vocab: usize },
}

impl Qwen4Text {
    fn from_dir(dir: &Path, vocab: usize) -> Result<Self, String> {
        // Only the reduced-vocabulary test fixture has no tokenizer.
        if vocab == 8192 && !has_tokenizer(dir) {
            return Ok(Self::Byte { vocab });
        }
        Ok(Self::Real(Box::new(Qwen4Tokenizer::from_dir(dir)?)))
    }

    fn encode(&self, text: &str) -> Result<Vec<u32>, String> {
        match self {
            Self::Real(t) => t.tokenize_segment(text, true),
            Self::Byte { vocab } => Ok(text
                .as_bytes()
                .iter()
                .map(|&b| (b as u32).min(vocab.saturating_sub(1) as u32))
                .collect()),
        }
    }

    fn decode(&self, ids: &[u32]) -> Result<String, String> {
        match self {
            Self::Real(t) => t.decode(ids),
            Self::Byte { .. } => {
                let mut s = String::with_capacity(ids.len() * 6);
                for &id in ids {
                    s.push_str(&format!("t{id} "));
                }
                Ok(s)
            }
        }
    }
}

/// One loaded target (+ optional drafter) with all CLI state.
///
/// Field order matters: `drafter` and `shortlist` own CUDA executable graphs and device
/// buffers allocated on `engine`'s primary `CudaContext`, so they must drop *before* `engine`.
pub struct Qwen4Runtime {
    pub drafter: Option<DFlash2Engine>,
    /// Draft head and memory guard stay live with the engine for the CUDA backend swap.
    #[allow(dead_code)]
    pub shortlist: Option<DraftShortlist>,
    pub engine: Qwen4Engine,
    #[allow(dead_code)]
    pub guard: MemoryGuard,
    pub cfg: Qwen4Config,
    pub max_seq_len: usize,
    pub model_dir: PathBuf,
    pub opts: Qwen4CliOptions,
    pub load_ms: f64,
    /// Validated LoRA adapter specs and the active (default) adapter fingerprint.
    pub lora: LoraCliConfig,
    pub lora_fp: AdapterFingerprint,
}

/// Central loader constructing the handwritten `sm_121a` CUDA Qwen4 engine (+ optional
/// DFlash2 drafter and lossless 64K draft-head shortlist).
pub fn load_qwen4_engine(model_dir: &Path, opts: &Qwen4CliOptions) -> Result<Qwen4Runtime, String> {
    let t0 = Instant::now();
    let cfg = Qwen4Config::from_dir(model_dir)?;
    let guard = MemoryGuard::new(MemoryGuardConfig {
        max_mem_bytes: opts.max_mem_gb.map(|gb| gb * GIB),
        os_reserve_bytes: opts.os_reserve_gb.map(|gb| gb * GIB),
    });
    let max_seq_len = plan_max_seq_len(model_dir, &cfg, opts, &guard)?;
    startup::report(LoadEvent::Context(max_seq_len));
    let drafter_dir = resolve_drafter_dir(model_dir, opts)?;
    let tap_mode = match std::env::var("BARE_QWEN4_TAP_MODE").ok().as_deref() {
        Some("attn_hc_mix_input") => Qwen4TapMode::AttnHcMixInput,
        Some("attn_hc_mix_next") | None => Qwen4TapMode::AttnHcMixNext,
        Some("stream_mean") => Qwen4TapMode::StreamMean,
        Some("stream0") => Qwen4TapMode::Stream0,
        Some(other) => {
            return Err(format!(
                "invalid BARE_QWEN4_TAP_MODE {other:?} (expected attn_hc_mix_next, attn_hc_mix_input, stream_mean, or stream0)"
            ));
        }
    };
    let drafter_cfg = drafter_dir.as_deref().map(DFlash2Config::from_dir).transpose()?;
    let lora = LoraCliConfig::build(&opts.lora_flags, true)?;
    let shortlist = if drafter_dir.is_some() && has_tokenizer(model_dir) && !opts.no_shortlist {
        startup::step(Step::Shortlist);
        let shortlist = DraftShortlist::for_qwen4(model_dir, opts.shortlist_len.min(cfg.vocab_size))?;
        startup::report(LoadEvent::Shortlist(shortlist.token_ids().len()));
        Some(shortlist)
    } else {
        None
    };
    startup::step(Step::Weights);
    let mut engine = Qwen4Engine::load_cuda_for_runtime(
        model_dir,
        0,
        max_seq_len,
        opts.fp8_dense,
        tap_mode,
        &guard,
        Qwen4Startup {
            drafter: drafter_dir.as_deref().zip(drafter_cfg.as_ref()),
            shortlist: shortlist.as_ref(),
            lora: &lora.specs,
            merge: lora.merge,
        },
    )?;
    if let Some(stats) = engine.prefill_pass_stats() {
        startup::report(LoadEvent::Prefill(stats.active_prefill_rows));
    }
    if !lora.specs.is_empty() {
        startup::step(Step::Adapters);
    }
    engine.set_exec_mode(opts.exec_mode)?;
    engine.set_cuda_graphs(true);
    let _ = engine.load_lora_adapters(&lora.specs, lora.merge)?;
    let lora_fp = activate_lora(&mut engine, &lora, lora.default_name(), |_, _| {})?;
    let mut drafter = None;
    if let Some(dir) = &drafter_dir {
        startup::step(Step::Dflash);
        let mut d = DFlash2Engine::load(dir, &engine, &guard, max_seq_len)?;
        if let Some(sl) = &shortlist {
            d.attach_shortlist(&engine, sl)?;
        }
        let max_k = d.cfg.block_size.saturating_sub(1).max(1);
        let accept_ms: Vec<(usize, bool)> = (1..=max_k + 1).map(|m| (m, false)).collect();
        startup::step(Step::Graphs);
        engine.prewarm_accept_graphs(&accept_ms)?;
        d.prewarm_draft_graphs(&engine, 1..=max_k)?;
        drafter = Some(d);
    } else {
        startup::step(Step::Graphs);
        engine.prewarm_verify_graphs(&[1])?;
    }
    Ok(Qwen4Runtime {
        drafter,
        shortlist,
        engine,
        guard,
        cfg,
        max_seq_len,
        model_dir: model_dir.to_path_buf(),
        opts: opts.clone(),
        load_ms: t0.elapsed().as_secs_f64() * 1000.0,
        lora,
        lora_fp,
    })
}

// ---------------------------------------------------------------------------------------
// Prompt rendering
// ---------------------------------------------------------------------------------------

fn chat_messages(system: Option<&str>, prompt: &str) -> Result<Vec<ChatValue>, String> {
    let mut values = Vec::new();
    if let Some(system) = system {
        values.push(
            serde_json::from_value(serde_json::json!({
                "role": "system", "content": system
            }))
            .map_err(|e| e.to_string())?,
        );
    }
    values.push(
        serde_json::from_value(serde_json::json!({
            "role": "user", "content": prompt
        }))
        .map_err(|e| e.to_string())?,
    );
    Ok(values)
}

fn render_prompt(
    text: &Qwen4Text,
    prompt: &str,
    raw: bool,
    opts: &Qwen4CliOptions,
) -> Result<Vec<u32>, String> {
    if raw {
        return text.encode(prompt);
    }
    let effort = opts
        .reasoning_effort
        .as_deref()
        .map(normalize_reasoning_effort)
        .transpose()?;
    if let Qwen4Text::Real(tokenizer) = text {
        let messages = chat_messages(opts.system.as_deref(), prompt)?;
        Qwen4ChatEncoder::new(tokenizer).render_tokens(
            &messages,
            None,
            ChatOptions {
                add_generation_prompt: true,
                reasoning_effort: effort,
                ..ChatOptions::default()
            },
        )
    } else {
        let mut plain = String::new();
        if let Some(system) = &opts.system {
            plain.push_str("System: ");
            plain.push_str(system);
            plain.push('\n');
        }
        plain.push_str("User: ");
        plain.push_str(prompt);
        plain.push_str("\nAssistant:");
        text.encode(&plain)
    }
}

// ---------------------------------------------------------------------------------------
// Instrumentation helpers
// ---------------------------------------------------------------------------------------

fn peak_rss_mib() -> u64 {
    let Ok(status) = std::fs::read_to_string("/proc/self/status") else { return 0 };
    for line in status.lines() {
        if let Some(value) = line.strip_prefix("VmHWM:") {
            return value.split_whitespace().next().and_then(|v| v.parse().ok()).unwrap_or(0) / 1024;
        }
    }
    0
}

/// GPU MiB is reported by the harness (`bench_qwen4.py`) via nvidia-smi. The CLI
/// itself runs under `flock /tmp/bare-gpu.lock`, so spawning a nested `flock` here
/// would deadlock; leave the field at zero when called from inside the lock.
fn gpu_memory_mib() -> u64 {
    0
}

fn hash_tokens(ids: &[u32]) -> String {
    ids.iter().fold(0xcbf2_9ce4_8422_2325u64, |h, &id| {
        (h ^ id as u64).wrapping_mul(0x100_0000_01b3)
    })
    .to_string()
}

fn print_text_event(event: Qwen4StreamEvent, first: &mut Option<Instant>) {
    match event {
        Qwen4StreamEvent::Reasoning(text) if !text.is_empty() => {
            first.get_or_insert_with(Instant::now);
            eprint!("\x1b[2m<think>{text}\x1b[0m");
        }
        Qwen4StreamEvent::Content(text) if !text.is_empty() => {
            first.get_or_insert_with(Instant::now);
            print!("{text}");
            let _ = std::io::Write::flush(&mut std::io::stdout());
        }
        Qwen4StreamEvent::ToolCall { index, id, name, arguments } => {
            first.get_or_insert_with(Instant::now);
            println!("\n[tool {index} {id} {name}] {arguments}");
        }
        _ => {}
    }
}

/// Acceptance (%), `mean_k` and accepted tokens per round.
fn spec_stats(out: &DflashOutput) -> (Option<f64>, Option<f64>, Option<f64>) {
    let accept = if out.examined > 0 {
        Some(out.accepted as f64 / out.examined as f64 * 100.0)
    } else {
        None
    };
    let steps = out.steps.max(1) as f64;
    let mean_k = Some(out.generation.token_ids.len() as f64 / steps);
    (accept, mean_k, out.accepted_per_round())
}

struct GenerationResult {
    gen: GenOutput,
    accept: Option<f64>,
    mean_k: Option<f64>,
    accepted_per_round: Option<f64>,
    ttft_ms: Option<f64>,
}

// ---------------------------------------------------------------------------------------
// `bare run`
// ---------------------------------------------------------------------------------------

pub struct RunRequest {
    pub prompt: String,
    pub raw: bool,
    pub max_tokens: usize,
}

/// Continue from restored logits. A repeated prefix is already on device, while
/// a suffix-only prompt is appended to the committed conversation.
fn resume_run(
    rt: &mut Qwen4Runtime,
    state: &mut RestoredSampler,
    prompt: &[u32],
    max_new: usize,
    mut emit: impl FnMut(u32),
) -> Result<GenerationResult, String> {
    let started = Instant::now();
    let suffix = prompt.strip_prefix(rt.engine.tokens()).unwrap_or(prompt);
    append_tokens(rt, suffix)?;
    state.history.extend(suffix);
    let mut tokens = Vec::new();
    let mut first = None;
    let limit = max_new.min(rt.max_seq_len.saturating_sub(rt.engine.pos()));
    if limit == 0 {
        return Err("checkpoint leaves no room for generation".into());
    }
    for _ in 0..limit {
        rt.engine.sync_logits()?;
        let logits = rt.engine.logits();
        let vocab = rt.engine.vocab_size();
        if logits.len() < vocab {
            return Err("restored logits are incomplete".into());
        }
        let token = if state.params.is_greedy() {
            bare_model::engine::argmax_f32(&logits[..vocab]) as u32
        } else {
            let rng = state.rng.as_mut().ok_or("missing checkpoint RNG")?;
            state.params.sample(logits, vocab, &state.history, rng)
        };
        first.get_or_insert_with(Instant::now);
        tokens.push(token);
        state.history.push(token);
        emit(token);
        append_tokens(rt, &[token])?;
        if rt.engine.is_stop_token(token) {
            break;
        }
    }
    let first = first.unwrap_or_else(Instant::now);
    let prefill_ms = first.duration_since(started).as_secs_f64() * 1000.0;
    let decode_ms = first.elapsed().as_secs_f64() * 1000.0;
    let decode_tok_s = tokens.len().saturating_sub(1) as f64 * 1000.0 / decode_ms.max(f64::EPSILON);
    Ok(GenerationResult {
        gen: GenOutput {
            token_ids: tokens,
            prefill_ms,
            decode_ms,
            decode_tok_s,
        },
        ttft_ms: Some(prefill_ms),
        accept: None,
        mean_k: None,
        accepted_per_round: None,
    })
}

pub fn run_qwen4(model_dir: &Path, opts: &Qwen4CliOptions, req: &RunRequest) -> Result<(), String> {
    if !req.raw && opts.system.is_none() && opts.reasoning_effort.is_none() {
        // Plain prompt still renders through the chat template in chat mode.
    }
    let text = Qwen4Text::from_dir(model_dir, Qwen4Config::from_dir(model_dir)?.vocab_size)?;
    let mut rt = load_qwen4_engine(model_dir, opts)?;
    let prompt = render_prompt(&text, &req.prompt, req.raw, opts)?;
    let effort = opts.reasoning_effort.as_deref().map(normalize_reasoning_effort).transpose()?
        .unwrap_or("off");
    let sampling = SamplingParams::default();
    let schema_data = match &opts.json_schema {
        Some(spec) => Some(load_schema(spec)?),
        None => None,
    };
    let vocabulary = if schema_data.is_some() { Some(TokenVocabulary::from_dir(model_dir)?) } else { None };
    let t0 = Instant::now();
    let mut output = Vec::new();
    let mut parser = Qwen4StreamParser::new(&[], "qwen4-run", effort != "off");
    let mut on_event = |event| { print_text_event(event, &mut None); };
    let save = opts.save_checkpoint.clone().or_else(|| std::env::var("BARE_QWEN4_SAVE_CHECKPOINT").ok());
    let restore = opts.restore_checkpoint.clone().or_else(|| std::env::var("BARE_QWEN4_RESTORE_CHECKPOINT").ok());
    if save.is_some() && schema_data.is_some() {
        return Err("a bitwise checkpoint cannot capture structured grammar state".into());
    }
    if let Some(tag) = &save {
        validate_checkpoint_tag(tag).map_err(|e| e.to_string())?;
    }
    let mut v2 = if save.is_some() || restore.is_some() {
        Some(
            SingleStore::open(&rt, &cache_metadata(&rt)?)?
                .ok_or("Qwen4 checkpoints require an SSD cache directory")?,
        )
    } else {
        None
    };
    let result = if let Some(key) = restore {
        if schema_data.is_some() {
            return Err("a checkpoint cannot resume a structured sampler without its grammar state".into());
        }
        let selector = crate::cache_v2_cli::parse_selector(&key)?;
        if let crate::cache_v2_cli::OwnedSelector::Tag(tag) = &selector {
            validate_checkpoint_tag(tag).map_err(|e| e.to_string())?;
        }
        let cache = v2.as_mut().expect("restore store");
        cache
            .restore(&mut rt, |store, source| {
                store.restore_by_selector(
                    selector.as_v2(),
                    source,
                    GuaranteeTier::BitwiseContinuation,
                    false,
                )
            })
            .map_err(|e| e.to_string())?;
        let state = cache.sampler.as_mut().ok_or("missing checkpoint sampler")?;
        let eos = rt.engine.eos_token_ids().to_vec();
        let mut hold = Utf8Hold::default();
        let mut first = None;
        let result = resume_run(&mut rt, state, &prompt, req.max_tokens, |token| {
            output.push(token);
            emit_ids(
                &text,
                &eos,
                &mut parser,
                &mut hold,
                &mut on_event,
                &mut first,
                &[token],
            );
        })?;
        flush_hold(&mut hold, &text, &mut parser, &mut on_event);
        result
    } else {
        generate_with_text(
        &mut rt, &prompt, req.max_tokens, schema_data.as_ref().zip(vocabulary.as_ref()),
        effort, &sampling, &text, &mut output, &mut on_event, &mut parser,
        )?
    };
    if let Some(tag) = save {
        let cache = v2.as_mut().expect("save store");
        if cache.sampler.is_none() {
            commit_output(&mut rt, &prompt, &result.gen.token_ids)?;
            cache.sampler = Some(greedy_sampler(&sampling, &prompt)?);
        }
        let saved = cache
            .save(&mut rt, Some(&tag), GuaranteeTier::BitwiseContinuation)
            .map_err(|e| e.to_string())?;
        eprintln!("Qwen4 saved checkpoint {} ({tag})", saved.ckpt_id.0);
    }
    println!();
    println!(
        "Qwen4: load {:.1} ms | TTFT {:.1} ms | decode {:.1} tok/s | tokens {} | hash {} | rss {} MiB | gpu {} MiB{}",
        rt.load_ms,
        result.ttft_ms.unwrap_or_else(|| t0.elapsed().as_secs_f64() * 1000.0),
        result.gen.decode_tok_s,
        result.gen.token_ids.len(),
        hash_tokens(&output),
        peak_rss_mib(),
        gpu_memory_mib(),
        result.accept.map(|a| format!(" | accept {a:.1}%")).unwrap_or_default(),
    );
    if let Some(k) = result.mean_k {
        println!("Qwen4 spec: mean_k {k:.2}");
    }
    if !rt.lora.infos.is_empty() {
        println!(
            "Qwen4 LoRA: active={} fp={} scale={:.2} merge={} loaded=[{}]",
            rt.lora.default_name().unwrap_or("base"),
            adapter_hex(&rt.lora_fp),
            rt.lora.scale,
            rt.lora.merge,
            rt.lora.summary()
        );
    }
    let _ = parser.finish();
    Ok(())
}

fn load_schema(spec: &str) -> Result<Schema, String> {
    let value = if spec.trim_start().starts_with('{') {
        serde_json::from_str(spec).map_err(|e| e.to_string())?
    } else {
        let bytes = std::fs::read(spec).map_err(|e| format!("{}: {e}", spec))?;
        serde_json::from_slice(&bytes).map_err(|e| e.to_string())?
    };
    Schema::compile(&value)
}

/// Holds back decoded tokens while their bytes end part-way through a UTF-8
/// character. A speculative step can end in the middle of a multi-byte
/// character (such as `√` or an emoji); decoding that step on its own turned
/// each half into U+FFFD. The held tokens are decoded together with the next
/// step's, so the character streams whole.
#[derive(Default)]
struct Utf8Hold {
    ids: Vec<u32>,
    held_steps: usize,
}

impl Utf8Hold {
    /// A UTF-8 character is at most 4 bytes, so at most 3 more steps can
    /// complete it; past that the replacement character is real and is sent.
    const MAX_HELD_STEPS: usize = 3;

    fn push(&mut self, text: &Qwen4Text, ids: &[u32]) -> Option<String> {
        self.ids.extend_from_slice(ids);
        let Ok(decoded) = text.decode(&self.ids) else {
            self.ids.clear();
            self.held_steps = 0;
            return None;
        };
        if decoded.ends_with('\u{fffd}') && self.held_steps < Self::MAX_HELD_STEPS {
            self.held_steps += 1;
            return None;
        }
        self.ids.clear();
        self.held_steps = 0;
        Some(decoded)
    }

    /// Decodes whatever is still held, at the end of a generation.
    fn flush(&mut self, text: &Qwen4Text) -> Option<String> {
        if self.ids.is_empty() {
            return None;
        }
        self.held_steps = 0;
        text.decode(&std::mem::take(&mut self.ids)).ok()
    }
}

fn emit_ids(
    text: &Qwen4Text,
    eos_ids: &[u32],
    parser: &mut Qwen4StreamParser<'_>,
    hold: &mut Utf8Hold,
    on_event: &mut dyn FnMut(Qwen4StreamEvent),
    first: &mut Option<Instant>,
    ids: &[u32],
) {
    let visible: Vec<u32> = ids
        .iter()
        .copied()
        .filter(|id| !eos_ids.contains(id))
        .collect();
    if visible.is_empty() {
        return;
    }
    if let Some(delta) = hold.push(text, &visible) {
        for event in parser.push(&delta) {
            first.get_or_insert_with(Instant::now);
            on_event(event);
        }
    }
}

fn flush_hold(
    hold: &mut Utf8Hold,
    text: &Qwen4Text,
    parser: &mut Qwen4StreamParser<'_>,
    on_event: &mut dyn FnMut(Qwen4StreamEvent),
) {
    if let Some(rest) = hold.flush(text) {
        for event in parser.push(&rest) {
            on_event(event);
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn generate_with_text(
    rt: &mut Qwen4Runtime,
    prompt: &[u32],
    max_new: usize,
    schema: Option<(&Schema, &TokenVocabulary)>,
    effort: &str,
    sampling: &SamplingParams,
    text: &Qwen4Text,
    output: &mut Vec<u32>,
    on_event: &mut dyn FnMut(Qwen4StreamEvent),
    parser: &mut Qwen4StreamParser<'_>,
) -> Result<GenerationResult, String> {
    let Qwen4Runtime { engine, drafter, opts, .. } = rt;
    let t_start = Instant::now();
    let mut first: Option<Instant> = None;
    let mut lookup = SuffixLookup::new(prompt);
    let spec_opts = SpecOptions { max_new_tokens: max_new, draft_steps: opts.draft_steps };
    let mut hold = Utf8Hold::default();

    if let Some(draft) = drafter.as_mut() {
        if let Some((schema, vocab)) = schema {
            let mut sampler = StructuredSampler::for_qwen4(schema, vocab, effort, sampling.seed)?;
            let out = generate_dflash2_structured_stream(
                engine, draft, prompt, spec_opts, sampling, &mut sampler,
                &mut |event| {
                    first.get_or_insert_with(Instant::now);
                    match event {
                        StructuredEvent::Reasoning(t) => on_event(Qwen4StreamEvent::Reasoning(t)),
                        StructuredEvent::Content(t) => on_event(Qwen4StreamEvent::Content(t)),
                        StructuredEvent::End => return false,
                        _ => {}
                    }
                    true
                },
            )?;
            output.extend_from_slice(&out.generation.token_ids);
            let (accept, mean_k, accepted_per_round) = spec_stats(&out);
            return Ok(GenerationResult {
                gen: out.generation, accept, mean_k, accepted_per_round,
                ttft_ms: first.map(|t| t.duration_since(t_start).as_secs_f64() * 1000.0),
            });
        }
        let eos_ids = engine.eos_token_ids().to_vec();
        let mut on_toks = |ids: &[u32]| {
            output.extend_from_slice(ids);
            emit_ids(text, &eos_ids, parser, &mut hold, on_event, &mut first, ids);
            true
        };
        let out = if sampling.is_greedy() {
            generate_dflash2_stream(engine, draft, prompt, spec_opts, Some(&mut lookup), &mut on_toks)?
        } else {
            generate_dflash2_sampled_with_lookup(engine, draft, prompt, spec_opts, sampling, &mut lookup, &mut on_toks)?
        };
        flush_hold(&mut hold, text, parser, on_event);
        let (accept, mean_k, accepted_per_round) = spec_stats(&out);
        return Ok(GenerationResult {
            gen: out.generation, accept, mean_k, accepted_per_round,
            ttft_ms: first.map(|t| t.duration_since(t_start).as_secs_f64() * 1000.0),
        });
    }

    if let Some((schema, vocab)) = schema {
        let mut sampler = StructuredSampler::for_qwen4(schema, vocab, effort, sampling.seed)?;
        sampler.set_history(sampling.history(prompt));
        let t_pre = Instant::now();
        let _ = engine.prefill(prompt)?;
        let prefill_ms = t_pre.elapsed().as_secs_f64() * 1000.0;
        let t_dec = Instant::now();
        let mut tokens = Vec::new();
        for step in 0..max_new {
            let token = sampler.next(engine.logits(), engine.vocab_size(), sampling)?;
            first.get_or_insert_with(Instant::now);
            match sampler.accept(token)? {
                StructuredEvent::Reasoning(t) => on_event(Qwen4StreamEvent::Reasoning(t)),
                StructuredEvent::Content(t) => on_event(Qwen4StreamEvent::Content(t)),
                StructuredEvent::End => {
                    output.push(token);
                    tokens.push(token);
                    break;
                }
                StructuredEvent::Boundary => {}
            }
            output.push(token);
            tokens.push(token);
            if step + 1 >= max_new || engine.pos() + 1 > engine.max_seq_len() {
                break;
            }
            engine.decode_step(token)?;
        }
        let decode_ms = t_dec.elapsed().as_secs_f64() * 1000.0;
        let decode_tok_s = if tokens.len() > 1 && decode_ms > 0.0 {
            (tokens.len() - 1) as f64 / (decode_ms / 1000.0)
        } else {
            0.0
        };
        let gen = GenOutput {
            token_ids: tokens, prefill_ms, decode_ms, decode_tok_s,
        };
        return Ok(GenerationResult {
            gen, accept: None, mean_k: None, accepted_per_round: None,
            ttft_ms: first.map(|t| t.duration_since(t_start).as_secs_f64() * 1000.0),
        });
    }

    let eos_ids = engine.eos_token_ids().to_vec();
    let gen = generate_stream(
        engine, prompt, max_new, sampling,
        &mut |ids| {
            output.extend_from_slice(ids);
            emit_ids(text, &eos_ids, parser, &mut hold, on_event, &mut first, ids);
            !ids.iter().any(|id| eos_ids.contains(id))
        },
    )?;
    flush_hold(&mut hold, text, parser, on_event);
    Ok(GenerationResult {
        gen, accept: None, mean_k: None, accepted_per_round: None,
        ttft_ms: first.map(|t| t.duration_since(t_start).as_secs_f64() * 1000.0),
    })
}

// ---------------------------------------------------------------------------------------
// `bare bench`
// ---------------------------------------------------------------------------------------

pub fn bench_qwen4(
    model_dir: &Path,
    opts: &Qwen4CliOptions,
    req: &RunRequest,
    presentation: crate::bench_cli::Presentation,
) -> Result<String, String> {
    let text = Qwen4Text::from_dir(model_dir, Qwen4Config::from_dir(model_dir)?.vocab_size)?;
    let mut rt = load_qwen4_engine(model_dir, opts)?;
    let prompt = render_prompt(&text, &req.prompt, req.raw, opts)?;
    let effort = opts.reasoning_effort.as_deref().map(normalize_reasoning_effort).transpose()?
        .unwrap_or("off");
    let sampling = SamplingParams::default();
    let schema_data = match &opts.json_schema {
        Some(spec) => Some(load_schema(spec)?),
        None => None,
    };
    let vocabulary = if schema_data.is_some() { Some(TokenVocabulary::from_dir(model_dir)?) } else { None };
    let mut output = Vec::new();
    let mut no_events = |_event| {};
    let mut parser = Qwen4StreamParser::new(&[], "qwen4-bench", effort != "off");

    for _ in 0..opts.warmup {
        rt.engine.reset_caches()?;
        output.clear();
        let _ = generate_with_text(
            &mut rt, &prompt, req.max_tokens.min(16), schema_data.as_ref().zip(vocabulary.as_ref()),
            effort, &sampling, &text, &mut output, &mut no_events, &mut parser,
        )?;
    }
    let mut ttft = 0.0;
    let mut decode = 0.0;
    let mut prefill = 0.0;
    let mut accept = 0.0;
    let mut mean_k = 0.0;
    let mut accepted_per_round = Vec::new();
    let mut tokens = 0usize;
    let bench_iters = opts.iters.max(1);
    let mut samples = Vec::with_capacity(bench_iters);
    for _ in 0..bench_iters {
        rt.engine.reset_caches()?;
        output.clear();
        let t = Instant::now();
        let result = generate_with_text(
            &mut rt, &prompt, req.max_tokens, schema_data.as_ref().zip(vocabulary.as_ref()),
            effort, &sampling, &text, &mut output, &mut no_events, &mut parser,
        )?;
        let elapsed_ms = t.elapsed().as_secs_f64() * 1000.0;
        let ttft_ms = result.ttft_ms.unwrap_or(elapsed_ms);
        let prefill_tok_s =
            prompt.len() as f64 / (result.gen.prefill_ms / 1000.0).max(f64::EPSILON);
        let accept_rate = result.accept.unwrap_or(0.0);
        let mean_k_i = result.mean_k.unwrap_or(0.0);
        let output_tokens = result.gen.token_ids.len();
        ttft += ttft_ms;
        decode += result.gen.decode_tok_s;
        prefill += prefill_tok_s;
        accept += accept_rate;
        mean_k += mean_k_i;
        accepted_per_round.extend(result.accepted_per_round);
        tokens += output_tokens;
        samples.push(crate::bench_cli::IterStat {
            solospec: None,
            prompt_tokens: prompt.len(),
            cached_tokens: 0,
            output_tokens,
            decode_tok_s: result.gen.decode_tok_s,
            ttft_ms,
            took_ms: elapsed_ms,
            prefill_tok_s,
            accept_rate_pct: accept_rate,
            mean_k: mean_k_i,
            decode_gpu_joules: None,
            decode_gpu_watts: None,
            gpu_tok_per_j: None,
            gpu_energy_method: None,
        });
    }
    let n = bench_iters as f64;
    let output_hash = hash_tokens(&output);
    let mut execution = crate::execution_json(opts.exec_mode, opts.fp8_dense, true);
    execution["dense"] = rt.cfg.dense_label(opts.fp8_dense).into();
    execution["ple"] = if rt.cfg.ple_dtype() == bare_model::DType::BF16 {
        "bf16"
    } else {
        "fp8"
    }
    .into();
    execution["lm_head"] = if opts.fp8_dense { "fp8" } else { "bf16" }.into();
    execution["native_fp8_projections"] = rt.cfg.native_fp8_projections.into();
    let mut json = serde_json::json!({
        "model": model_dir.to_string_lossy(),
        "spec": opts.use_spec,
        "fp8_dense": opts.fp8_dense,
        "prompt_tokens": prompt.len(),
        "completion_tokens": tokens / bench_iters,
        "cold_load_ms": rt.load_ms,
        "ttft_ms": ttft / n,
        "prefill_tok_s": prefill / n,
        "decode_tok_s": decode / n,
        "accept_rate_pct": accept / n,
        "mean_k": mean_k / n,
        "output_hash": output_hash,
        "execution": execution,
        "rss_mib": peak_rss_mib(),
        "gpu_mib": gpu_memory_mib(),
        "lora": rt.lora.default_name(),
        "lora_merge": rt.lora.merge,
        "lora_scale": rt.lora.scale,
    });
    crate::bench_cli::set_accepted_per_round(&mut json, &accepted_per_round);
    let mut tags = vec![opts.exec_mode.as_str()];
    let mut provenance = crate::bench_cli::local_provenance(model_dir, opts.use_spec);
    if rt.cfg.native_fp8_projections > 0 {
        tags.extend(["native-fp8", "bf16-ple"]);
        provenance.quant = "NVFP4 + FP8 + BF16".into();
    }
    if opts.fp8_dense {
        tags.push("fp8-dense");
    }
    if opts.use_spec {
        tags.push("DFlash2");
    }
    Ok(crate::bench_cli::render_local(
        crate::bench_cli::LocalReport {
            model_id: crate::bench_cli::path_label(model_dir),
            mode_summary: crate::bench_cli::join_mode("local", &tags, opts.warmup, bench_iters),
            iterations: samples,
            cold_load_ms: rt.load_ms,
            output_hash: Some(output_hash),
            provenance,
            json,
            presentation,
        },
    ))
}

// ---------------------------------------------------------------------------------------
// HTTP / chat backend
// ---------------------------------------------------------------------------------------

// FAST state must never be restored into an EXACT conversation, or vice versa.
// Keep the original EXACT cache key unchanged.
fn cache_fingerprint(dir: &Path, mode: bare_model::ExecMode) -> Result<[u8; 16], String> {
    let mut fp = checkpoint_fingerprint(dir)?;
    if mode == bare_model::ExecMode::Fast {
        // Longer than the fingerprint: wrap around, so that the version counts too.
        for (i, salt) in b"q4-fast-hc-wy-w8a8-v2".iter().enumerate() {
            fp[i % 16] ^= salt;
        }
    }
    Ok(fp)
}

fn cache_metadata(rt: &Qwen4Runtime) -> Result<Qwen4CacheMetadata, String> {
    Ok(Qwen4CacheMetadata {
        checkpoint_fingerprint: cache_fingerprint(&rt.model_dir, rt.opts.exec_mode)?,
        fp8_dense: rt.opts.fp8_dense,
        w4a4_experts: true,
        tap_layer_ids: rt.engine.tap_layer_ids().to_vec(),
        tap_mode: 0,
    })
}

fn validate_qwen4_choice(params: &GenerateParams) -> Result<(), String> {
    if params.prompt_ids.is_some() {
        return Err("token-ID completion prompts are unavailable on this backend".into());
    }
    let Some(choice) = &params.tool_choice else {
        return Ok(());
    };
    let tools = params.tools.as_deref().unwrap_or_default();
    if choice == "auto" || choice == "none" {
        return Ok(());
    }
    if choice == "required" {
        if tools.is_empty() {
            return Err("required tool_choice needs tools".into());
        }
    } else {
        let name = choice["function"]["name"]
            .as_str()
            .ok_or("missing chosen tool name")?;
        if !tools.iter().any(|tool| tool["function"]["name"] == name) {
            return Err("tool_choice names an undeclared tool".into());
        }
    }
    if !params.is_chat || !matches!(params.response_format, ResponseFormat::Text) {
        return Err("Qwen4 cannot enforce tool_choice outside text chat generation".into());
    }
    Ok(())
}

struct ChatRequest {
    messages: String,
    tools: Option<String>,
}

impl ChatRequest {
    fn new(params: &GenerateParams, wire: Option<&WireChat>) -> Self {
        Self {
            messages: qwen4_messages_json(params, wire),
            tools: wire.and_then(|w| w.tools_json.clone()).or_else(|| {
                params
                    .tools
                    .as_ref()
                    .map(|t| serde_json::to_string(t).expect("JSON tools"))
            }),
        }
    }

    fn request<'a>(&'a self, params: &'a GenerateParams) -> Qwen4ServeRequest<'a> {
        Qwen4ServeRequest {
            id: "count",
            messages_json: &self.messages,
            tools_json: self.tools.as_deref(),
            tool_choice: params.tool_choice.as_ref(),
            effort: params.qwen4_reasoning_effort(),
            schema: None,
            max_new_tokens: params.max_tokens.max(1),
            sampling: crate::sampling_params(params),
            draft_steps: 0,
            suffix_lookup: true,
            requested_adapter: None,
        }
    }
}

fn single_prompt(
    text: &Qwen4Text,
    params: &GenerateParams,
    wire: Option<&WireChat>,
) -> Result<(Vec<u32>, Vec<Value>, bool), String> {
    validate_qwen4_choice(params)?;
    if let (true, Qwen4Text::Real(tok)) = (params.is_chat, text) {
        let plan = prompt_plan(tok, &ChatRequest::new(params, wire).request(params))?;
        return Ok((plan.tokens, plan.tools, plan.tools_required));
    }
    if params
        .tool_choice
        .as_ref()
        .is_some_and(|c| c == "required" || c.is_object())
    {
        return Err("Qwen4 cannot enforce tool_choice without a chat tokenizer".into());
    }
    Ok((text.encode(&params.prompt)?, Vec::new(), false))
}

#[derive(Default)]
struct VisibleStops {
    pending: crate::qwen35_cli::StopText,
    matched: Option<String>,
}

impl VisibleStops {
    fn emit(
        &mut self,
        event: StreamEvent,
        stops: &[String],
        send: &mut dyn FnMut(StreamEvent) -> bool,
    ) -> bool {
        if self.matched.is_some() {
            return false;
        }
        let StreamEvent::Content(text) = event else {
            return send(event);
        };
        let (safe, matched) = self.pending.push(text, stops);
        if !safe.is_empty() && !send(StreamEvent::Content(safe)) {
            return false;
        }
        self.matched = matched.map(str::to_owned);
        self.matched.is_none()
    }

    fn finish(self, stats: &mut GenerateStats, send: &mut dyn FnMut(StreamEvent) -> bool) {
        if let Some(stop) = self.matched {
            stats.stop_sequence = Some(stop);
            stats.finish_reason = "stop".into();
        } else if stats.finish_reason != "cancelled"
            && !self.pending.0.is_empty()
            && !send(StreamEvent::Content(self.pending.0))
        {
            stats.finish_reason = "cancelled".into();
        }
    }
}

use bare_model::prefix_cache::ssd_cache::{
    format::{quant_flags, CkptId, ExecModeWire, FormatError, GuaranteeTier},
    index::{ckpt_filename, IndexError},
    inspect_v2::inspect_v2_store,
    page_state::PageMetaTable,
    sampler_bridge::{runtime_build_sha256, sampler_from_wire, sampler_to_wire, RestoredSampler},
    v2_store::{
        StoreError, StoreResult, V2PrefixHit, V2RestoreReport, V2SaveReport, V2Selector, V2Store,
        V2StoreConfig,
    },
};
use bare_model::qwen4_v2::{
    invalidate_from_pos, qwen4_compat_spec, HybridPageSource, Qwen4CompatIdentity, Qwen4ContiguousAdapter,
    QWEN4_V2_PAGE_TOKENS,
};
use bare_server::checkpoints::{
    validate_checkpoint_tag, CheckpointError, CheckpointSelectorDto, CheckpointSummaryDto, CheckpointTierDto,
    RestoreCheckpointRequest, RestoreCheckpointResponse, SaveCheckpointRequest, SaveCheckpointResponse,
    VerifyCheckpointResponse,
};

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
        StoreError::Invalid("bitwise save requires exact mode and sampler") => E::Incompatible(message),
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
fn selector(sel: &CheckpointSelectorDto) -> Result<V2Selector<'_>, CheckpointError> {
    match sel {
        CheckpointSelectorDto::Id(0) => Err(CheckpointError::NotFound("zero checkpoint id".into())),
        CheckpointSelectorDto::Id(id) => Ok(V2Selector::Id(CkptId(*id))),
        CheckpointSelectorDto::Tag(tag) => {
            validate_checkpoint_tag(tag)?;
            Ok(V2Selector::Tag(tag))
        }
    }
}

fn v2_config(opts: &Qwen4CliOptions) -> Option<V2StoreConfig> {
    opts.ssd_cache
        .clone()
        .or_else(SsdCacheConfig::from_env)
        .map(|cfg| V2StoreConfig {
            dir: cfg.dir,
            max_bytes: cfg.max_bytes,
            ..Default::default()
        })
}

fn identity(
    meta: &Qwen4CacheMetadata,
    opts: &Qwen4CliOptions,
    drafter: Option<&Path>,
    adapter_fp: AdapterFingerprint,
) -> Result<Qwen4CompatIdentity, String> {
    let mut flags = quant_flags::W4A4_EXPERTS;
    if opts.fp8_dense {
        flags |= quant_flags::FP8_DENSE;
    }
    let mut drafter_fp = [0; 16];
    if let Some(dir) = drafter {
        flags |= quant_flags::HAS_DRAFTER;
        drafter_fp = checkpoint_fingerprint(dir)?;
        // Single-file drafters have no sharded safetensors index.
        use std::os::unix::fs::MetadataExt;
        let file = dir
            .join("model.safetensors")
            .metadata()
            .map_err(|e| e.to_string())?;
        let stamp = file.ino() ^ file.len().rotate_left(17) ^ file.mtime_nsec() as u64;
        for (byte, salt) in drafter_fp
            .iter_mut()
            .zip(stamp.to_le_bytes().into_iter().chain(file.mtime().to_le_bytes()))
        {
            *byte ^= salt;
        }
    }
    Ok(Qwen4CompatIdentity {
        exec_mode: match opts.exec_mode {
            bare_model::ExecMode::Exact => ExecModeWire::Exact,
            bare_model::ExecMode::Fast => ExecModeWire::Fast,
        },
        quant_flags: flags,
        sm_arch_code: 1210,
        model_fingerprint: meta.checkpoint_fingerprint,
        adapter_fp,
        drafter_fp,
        runtime_build_sha256: runtime_build_sha256(),
    })
}

fn require_committed(tokens: &[u32]) -> StoreResult<()> {
    if tokens.is_empty() {
        return Err(IndexError::CheckpointNotFound.into());
    }
    Ok(())
}

struct SingleStore {
    dir: PathBuf,
    store: Mutex<V2Store>,
    identity: Qwen4CompatIdentity,
    meta: PageMetaTable,
    sampler: Option<RestoredSampler>,
    resume: bool,
}

impl SingleStore {
    fn open(rt: &Qwen4Runtime, meta: &Qwen4CacheMetadata) -> Result<Option<Self>, String> {
        let Some(config) = v2_config(&rt.opts) else {
            return Ok(None);
        };
        let draft = resolve_drafter_dir(&rt.model_dir, &rt.opts)?;
        let identity = identity(meta, &rt.opts, draft.as_deref(), rt.lora_fp)?;
        Ok(Some(Self {
            dir: config.dir.clone(),
            store: Mutex::new(V2Store::open_with_config(config).map_err(|e| e.to_string())?),
            identity,
            meta: PageMetaTable::new(rt.max_seq_len.div_ceil(QWEN4_V2_PAGE_TOKENS)),
            sampler: None,
            resume: false,
        }))
    }

    fn visit<T>(
        &mut self,
        rt: &mut Qwen4Runtime,
        op: impl FnOnce(&mut V2Store, &mut dyn HybridPageSource) -> StoreResult<T>,
    ) -> StoreResult<T> {
        let store = self
            .store
            .get_mut()
            .map_err(|_| StoreError::Index(IndexError::NeedsRecovery))?;
        let mut adapter = Qwen4ContiguousAdapter::with_page_meta(
            &mut rt.engine,
            rt.drafter.as_mut(),
            &self.identity,
            self.meta.clone(),
        )
        .map_err(StoreError::Source)?;
        if let Some(state) = &self.sampler {
            adapter.set_sampler(Some(
                sampler_to_wire(
                    &state.params,
                    state.rng.as_ref(),
                    &state.history,
                    state.prompt_len,
                )
                .map_err(StoreError::Source)?,
            ));
        }
        let result = op(store, &mut adapter);
        let invalid = result.is_err() && adapter.committed_tokens().is_empty();
        self.meta = adapter.into_page_meta();
        if invalid {
            self.sampler = None;
            rt.engine.reset_caches().map_err(StoreError::Source)?;
        }
        result
    }

    fn best(&mut self, rt: &Qwen4Runtime, prompt: &[u32]) -> Result<Option<V2PrefixHit>, String> {
        rt.engine.ctx().set_current().map_err(|e| e.to_string())?;
        let view = rt.engine.state_view(rt.drafter.as_ref())?;
        let layout = Qwen4ContiguousAdapter::layout_for(&view);
        let compat = qwen4_compat_spec(&layout, &self.identity)?;
        Ok(self
            .store
            .get_mut()
            .map_err(|_| "checkpoint store unavailable")?
            .best_prefix_match(prompt, &compat, GuaranteeTier::KvRestore, false))
    }

    fn restore(
        &mut self,
        rt: &mut Qwen4Runtime,
        read: impl FnOnce(&mut V2Store, &mut dyn HybridPageSource) -> StoreResult<V2RestoreReport>,
    ) -> StoreResult<V2RestoreReport> {
        let report = self.visit(rt, read)?;
        let result = (|| -> Result<(), String> {
            if report.restored_tokens == 0 && !report.committed_tokens.is_empty() {
                self.meta.reset_all();
                rt.engine.reset_caches()?;
                append_tokens(rt, &report.committed_tokens)?;
            } else {
                rt.engine.adopt_restored(report.committed_tokens.clone())?;
            }
            self.sampler = report.sampler.as_ref().map(sampler_from_wire).transpose()?;
            Ok(())
        })();
        if let Err(error) = result {
            self.meta.reset_all();
            self.sampler = None;
            let _ = rt.engine.reset_caches();
            return Err(StoreError::Source(error));
        }
        Ok(report)
    }

    fn save(
        &mut self,
        rt: &mut Qwen4Runtime,
        tag: Option<&str>,
        tier: GuaranteeTier,
    ) -> StoreResult<V2SaveReport> {
        require_committed(rt.engine.tokens())?;
        self.visit(rt, |store, source| {
            store.poll_lru_spills(source)?;
            store.save_pinned(source, None, tag, tier)
        })
    }

    fn spill(&mut self, rt: &mut Qwen4Runtime) -> StoreResult<bool> {
        self.visit(rt, |store, source| {
            store.poll_lru_spills(source)?;
            store.enqueue_lru_spill(source)
        })
    }
}

fn commit_output(rt: &mut Qwen4Runtime, prompt: &[u32], generated: &[u32]) -> Result<(), String> {
    let committed = rt.engine.tokens();
    let suffix = committed
        .strip_prefix(prompt)
        .ok_or("Qwen4 committed prompt mismatch")?;
    let remaining = generated
        .strip_prefix(suffix)
        .ok_or("Qwen4 committed output mismatch")?;
    append_tokens(rt, remaining)
}

fn append_tokens(rt: &mut Qwen4Runtime, tokens: &[u32]) -> Result<(), String> {
    if tokens.len() > rt.max_seq_len.saturating_sub(rt.engine.pos()) {
        return Err("checkpoint exceeds Qwen4 context".into());
    }
    for chunk in tokens.chunks(QWEN4_MAX_PREFILL_B) {
        if let Some(draft) = &mut rt.drafter {
            prefill_dflash2_chunk(&mut rt.engine, draft, chunk, 0)?;
        } else {
            rt.engine.prefill(chunk)?;
        }
    }
    Ok(())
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

trait CheckpointHost {
    fn storage(&self) -> Option<(&Mutex<V2Store>, &Path)>;
    fn save_live(&mut self, tag: Option<&str>, tier: GuaranteeTier) -> StoreResult<V2SaveReport>;
    fn restore_live(
        &mut self,
        sel: V2Selector<'_>,
        tier: GuaranteeTier,
        fallback: bool,
    ) -> StoreResult<V2RestoreReport>;

    fn locked_store(&self) -> Result<(std::sync::MutexGuard<'_, V2Store>, &Path), CheckpointError> {
        let (store, dir) = self.storage().ok_or(CheckpointError::Unsupported)?;
        Ok((
            store
                .lock()
                .map_err(|_| CheckpointError::Busy("checkpoint store unavailable".into()))?,
            dir,
        ))
    }

    fn save_admin(&mut self, req: &SaveCheckpointRequest) -> Result<SaveCheckpointResponse, CheckpointError> {
        self.storage().ok_or(CheckpointError::Unsupported)?;
        if let Some(tag) = &req.tag {
            validate_checkpoint_tag(tag)?;
        }
        let report = self
            .save_live(req.tag.as_deref(), model_tier(req.tier))
            .map_err(checkpoint_error)?;
        let (store, dir) = self.locked_store()?;
        Ok(SaveCheckpointResponse {
            checkpoint: checkpoint_summary(&store, dir, report.ckpt_id, req.tag.clone())?,
            written_bytes: report.bytes_written,
        })
    }

    fn restore_admin(
        &mut self,
        req: &RestoreCheckpointRequest,
    ) -> Result<RestoreCheckpointResponse, CheckpointError> {
        self.storage().ok_or(CheckpointError::Unsupported)?;
        let report = self
            .restore_live(
                selector(&req.selector)?,
                model_tier(req.min_tier),
                req.allow_context_fallback,
            )
            .map_err(checkpoint_error)?;
        Ok(RestoreCheckpointResponse {
            id: report.ckpt_id.0,
            tier: wire_tier(report.achieved_tier),
            restored_tokens: report.restored_tokens as u32,
            reprefill_tokens: (report.committed_tokens.len() - report.restored_tokens) as u32,
        })
    }

    fn list_admin(&self) -> Result<Vec<CheckpointSummaryDto>, CheckpointError> {
        let (store, dir) = self.locked_store()?;
        let pins = store.list_checkpoints().map_err(checkpoint_error)?;
        let status = inspect_v2_store(dir).map_err(CheckpointError::Io)?;
        if let Some(reason) = status.pins_log_error {
            return Err(CheckpointError::Integrity(reason));
        }
        pins.into_iter()
            .map(|pin| {
                let tag = status
                    .checkpoints
                    .iter()
                    .find(|c| c.ckpt_id == pin.ckpt_id)
                    .and_then(|c| c.tags.first())
                    .cloned();
                checkpoint_summary(&store, dir, CkptId(pin.ckpt_id), tag)
            })
            .collect()
    }

    fn verify_admin(&self, sel: &CheckpointSelectorDto) -> Result<VerifyCheckpointResponse, CheckpointError> {
        let (store, dir) = self.locked_store()?;
        let report = store.verify(selector(sel)?).map_err(checkpoint_error)?;
        let summary = checkpoint_summary(&store, dir, report.ckpt_id, None)?;
        Ok(VerifyCheckpointResponse {
            id: summary.id,
            valid: report.mutable_state_ok,
            pages_checked: report.verified_pages as u32,
            bytes_checked: summary.stored_bytes,
            error: None,
        })
    }

    fn unpin_admin(&mut self, sel: &CheckpointSelectorDto) -> Result<(), CheckpointError> {
        let (mut store, _) = self.locked_store()?;
        let id = match selector(sel)? {
            V2Selector::Id(id) => id,
            V2Selector::Tag(tag) => store
                .resolve_tag(tag)
                .map_err(checkpoint_error)?
                .ok_or_else(|| CheckpointError::NotFound(tag.into()))?,
        };
        store.unpin_checkpoint(id).map_err(checkpoint_error)
    }
}

macro_rules! checkpoint_methods {
    () => {
        fn save_checkpoint(
            &mut self,
            req: &SaveCheckpointRequest,
        ) -> Result<SaveCheckpointResponse, CheckpointError> {
            self.save_admin(req)
        }
        fn restore_checkpoint(
            &mut self,
            req: &RestoreCheckpointRequest,
        ) -> Result<RestoreCheckpointResponse, CheckpointError> {
            self.restore_admin(req)
        }
        fn list_checkpoints(&self) -> Result<Vec<CheckpointSummaryDto>, CheckpointError> {
            self.list_admin()
        }
        fn verify_checkpoint(
            &self,
            sel: &CheckpointSelectorDto,
        ) -> Result<VerifyCheckpointResponse, CheckpointError> {
            self.verify_admin(sel)
        }
        fn unpin_checkpoint(&mut self, sel: &CheckpointSelectorDto) -> Result<(), CheckpointError> {
            self.unpin_admin(sel)
        }
    };
}

impl CheckpointHost for Qwen4ServeBackend {
    fn storage(&self) -> Option<(&Mutex<V2Store>, &Path)> {
        self.v2.as_ref().map(|v| (&v.store, v.dir.as_path()))
    }
    fn save_live(&mut self, tag: Option<&str>, tier: GuaranteeTier) -> StoreResult<V2SaveReport> {
        self.v2.as_mut().ok_or(StoreError::Invalid("SSD disabled"))?.save(
            self.rt.get_mut().unwrap(),
            tag,
            tier,
        )
    }
    fn restore_live(
        &mut self,
        sel: V2Selector<'_>,
        tier: GuaranteeTier,
        fallback: bool,
    ) -> StoreResult<V2RestoreReport> {
        self.pending_checkpoint = false;
        let v2 = self.v2.as_mut().ok_or(StoreError::Invalid("SSD disabled"))?;
        let report = v2.restore(self.rt.get_mut().unwrap(), |store, source| {
            store.restore_by_selector(sel, source, tier, fallback)
        })?;
        v2.resume = report.achieved_tier == GuaranteeTier::BitwiseContinuation;
        Ok(report)
    }
}
impl CheckpointHost for Qwen4MultiLaneServeBackend {
    fn storage(&self) -> Option<(&Mutex<V2Store>, &Path)> {
        Some((self.inner.checkpoint_store()?, self.dir.as_deref()?))
    }
    fn save_live(&mut self, tag: Option<&str>, tier: GuaranteeTier) -> StoreResult<V2SaveReport> {
        self.inner.save_checkpoint(tag, tier)
    }
    fn restore_live(
        &mut self,
        sel: V2Selector<'_>,
        tier: GuaranteeTier,
        fallback: bool,
    ) -> StoreResult<V2RestoreReport> {
        self.inner.restore_checkpoint(sel, tier, fallback)
    }
}

fn greedy_sampler(params: &SamplingParams, prompt: &[u32]) -> Result<RestoredSampler, String> {
    let wire = sampler_to_wire(params, None, &params.history(prompt), prompt.len() as u32)?;
    sampler_from_wire(&wire)
}

// Preserve the actual sampling cursor. The generic generator owns its RNG and
// drops it at return, so use the same sampling operations here for SSD sessions.
fn sampled_turn(
    engine: &mut Qwen4Engine,
    prompt: &[u32],
    suffix: &[u32],
    limit: usize,
    params: &SamplingParams,
    state: &mut Option<RestoredSampler>,
    emit: &mut dyn FnMut(&[u32]) -> bool,
) -> Result<GenOutput, String> {
    let started = Instant::now();
    engine.prepare_generation(false);
    engine.prefill(suffix)?;
    let (mut rng, mut history, prompt_len) = match state.take() {
        Some(saved) => (
            saved.rng.ok_or("missing checkpoint RNG")?,
            saved.history,
            saved.prompt_len,
        ),
        None => (
            bare_model::sampling::Rng::from_seed(params.seed),
            params.history(prompt),
            prompt.len() as u32,
        ),
    };
    let mut tokens = Vec::new();
    let mut prefill_ms = 0.0;
    let mut decode = Instant::now();
    for step in 0..limit {
        engine.sync_logits()?;
        let token = params.sample(engine.logits(), engine.vocab_size(), &history, &mut rng);
        if step == 0 {
            prefill_ms = started.elapsed().as_secs_f64() * 1000.0;
            decode = Instant::now();
        }
        history.push(token);
        tokens.push(token);
        if !emit(&[token]) || engine.is_stop_token(token) || step + 1 == limit {
            break;
        }
        engine.decode_step(token)?;
    }
    let decode_ms = decode.elapsed().as_secs_f64() * 1000.0;
    let decode_tok_s = tokens.len().saturating_sub(1) as f64 * 1000.0 / decode_ms.max(f64::EPSILON);
    *state = Some(RestoredSampler {
        params: params.clone(),
        rng: Some(rng),
        history,
        prompt_len,
    });
    Ok(GenOutput {
        token_ids: tokens,
        prefill_ms,
        decode_ms,
        decode_tok_s,
    })
}

/// OpenAI/Anthropic backend used by both `bare serve` and direct `bare chat`.
///
/// `cache` drops before `rt` so any device-backed L1 snapshot buffers release while
/// `rt.engine`'s `CudaContext` is still live.
pub struct Qwen4ServeBackend {
    v2: Option<SingleStore>,
    cache: Mutex<Qwen4PrefixCache>,
    rt: Mutex<Qwen4Runtime>,
    text: Qwen4Text,
    model_id: String,
    lora: LoraCliConfig,
    vocabulary: Option<TokenVocabulary>,
    pending_checkpoint: bool,
    tap: Tap,
}

fn single_cache(
    guard: &MemoryGuard,
    host: &HostMemInfo,
    meta: Qwen4CacheMetadata,
    override_gb: Option<&str>,
) -> Result<Qwen4PrefixCache, String> {
    let cache = Qwen4PrefixCache::for_paged_serving(
        guard,
        host,
        DEFAULT_PREFIX_CACHE_RAM_PERCENT,
        meta.clone(),
        None,
    )?;
    let cap = parse_qwen4_l1_cache_bytes(override_gb, cache.capacity_bytes());
    if cap < cache.capacity_bytes() {
        Qwen4PrefixCache::new(cap, meta, None)
    } else {
        Ok(cache)
    }
}

fn parse_qwen4_l1_cache_bytes(val: Option<&str>, default_bytes: usize) -> usize {
    const MIN_L1_BYTES: usize = 64 * 1024 * 1024;
    let Some(raw) = val.map(str::trim).filter(|s| !s.is_empty()) else {
        return default_bytes;
    };
    match raw.parse::<f64>() {
        Ok(gib) if gib.is_finite() && gib > 0.0 => {
            let bytes = (gib * (1024.0 * 1024.0 * 1024.0)).round() as usize;
            bytes.max(MIN_L1_BYTES)
        }
        _ => default_bytes,
    }
}

/// Which prefix snapshot source wins for a serving request.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum RestoreSource {
    Live,
    L1,
    L2,
}

/// Fast L1 must win a tie with the SSD tier: after every checkpoint both hold the same
/// snapshot length, and L1 restores from device-backed RAM without an NVMe read.
fn choose_restore_source(cached: usize, l1_len: usize, l2_len: usize) -> RestoreSource {
    if l2_len > cached && l2_len > l1_len {
        RestoreSource::L2
    } else if l1_len > cached {
        RestoreSource::L1
    } else {
        RestoreSource::Live
    }
}

/// Start of the final `1..=QWEN4_MAX_PREFILL_B` prefill chunk handed to the generator.
///
/// Stepping `[reuse..final_start)` in fixed `QWEN4_MAX_PREFILL_B` slices produces the
/// exact same chunk boundaries as `prompt[reuse..].chunks(QWEN4_MAX_PREFILL_B)`, so
/// cancellation-observable serving prefill is bit-for-bit identical to unchunked EXACT
/// prefill across every prompt length while never introducing ragged intermediate tails.
fn final_prefill_chunk_start(prompt_len: usize, reuse: usize) -> usize {
    let suffix = prompt_len.saturating_sub(reuse);
    if suffix <= QWEN4_MAX_PREFILL_B {
        reuse
    } else {
        let rem = suffix % QWEN4_MAX_PREFILL_B;
        let tail = if rem == 0 { QWEN4_MAX_PREFILL_B } else { rem };
        prompt_len - tail
    }
}

/// Prefill `[reuse..final_start)` in exact `QWEN4_MAX_PREFILL_B` cancellation-observable
/// chunks. Returns `(cancelled, prefill_ms)`; on disconnect the already-committed prefix
/// stays in the engine for `after_turn`'s checkpoint.
fn stream_prefill_chunks(
    prompt: &[u32],
    reuse: usize,
    final_start: usize,
    mut prefill: impl FnMut(&[u32]) -> Result<(), String>,
    mut progress: impl FnMut(usize) -> bool,
) -> Result<(bool, f64), String> {
    if final_start <= reuse {
        return Ok((false, 0.0));
    }
    let started = Instant::now();
    for chunk in prompt[reuse..final_start].chunks(QWEN4_MAX_PREFILL_B) {
        prefill(chunk)?;
        if !progress(chunk.len()) {
            return Ok((true, started.elapsed().as_secs_f64() * 1000.0));
        }
    }
    Ok((false, started.elapsed().as_secs_f64() * 1000.0))
}

/// Prefill one chunk and commit only the `CTX_PREFILL_BATCH`-aligned rows that survive in
/// DFlash2's sliding ring. Chunks strictly before `window_start` skip DFlash2 completely.
fn prefill_dflash2_chunk(
    engine: &mut Qwen4Engine,
    drafter: &mut DFlash2Engine,
    chunk: &[u32],
    window_start: usize,
) -> Result<(), String> {
    if engine.pos() + chunk.len() <= window_start {
        engine.prefill(chunk)?;
    } else {
        engine.prefill_with_taps(chunk, &mut |target, pos, taps, rows| {
            drafter.commit_context_from(target, taps, pos, rows, window_start)
        })?;
    }
    Ok(())
}

fn load_once<T>(slot: &mut Option<T>, load: impl FnOnce() -> Result<T, String>) -> Result<&T, String> {
    if slot.is_none() {
        *slot = Some(load()?);
    }
    Ok(slot.as_ref().unwrap())
}

impl Qwen4ServeBackend {
    pub fn load(
        model_dir: &Path,
        model_id: String,
        opts: &Qwen4CliOptions,
    ) -> Result<Self, String> {
        Self::load_with_default_policy(model_dir, model_id, opts, true)
    }

    pub fn load_for_http(
        model_dir: &Path,
        model_id: String,
        opts: &Qwen4CliOptions,
    ) -> Result<Self, String> {
        Self::load_with_default_policy(model_dir, model_id, opts, false)
    }

    fn load_with_default_policy(
        model_dir: &Path,
        model_id: String,
        opts: &Qwen4CliOptions,
        auto_default: bool,
    ) -> Result<Self, String> {
        let mut rt = load_qwen4_engine(model_dir, opts)?;
        startup::step(Step::Cache);
        let lora = LoraCliConfig::build(&opts.lora_flags, auto_default)?;
        rt.lora_fp = activate_lora(&mut rt.engine, &lora, lora.default_name(), |_, _| {})?;
        rt.lora = lora.clone();
        let text = Qwen4Text::from_dir(model_dir, rt.cfg.vocab_size)?;
        let meta = cache_metadata(&rt)?;
        let v2 = SingleStore::open(&rt, &meta)?;
        let host = HostMemInfo::read_proc_meminfo().map_err(|e| e.to_string())?;
        let mut cache = single_cache(
            &rt.guard,
            &host,
            meta,
            std::env::var("BARE_QWEN4_L1_CACHE_GB").ok().as_deref(),
        )?;
        cache.set_active_adapter(rt.lora_fp, lora.default_name());
        Ok(Self {
            v2,
            cache: Mutex::new(cache),
            rt: Mutex::new(rt),
            text,
            model_id,
            lora,
            vocabulary: None,
            pending_checkpoint: false,
            tap: Tap::default(),
        })
    }

    pub fn max_seq_len(&self) -> usize {
        self.rt.lock().unwrap().max_seq_len
    }

    /// Persists the committed GPU device state into L1 (when within the L1 budget) and
    /// `.bssd` L2 (when configured). Invoked via `InferenceBackend::after_turn` *after*
    /// `usage` + `[DONE]` have already flushed to the client, so post-turn SSD/RAM copies
    /// never delay the end of a streamed sentence.
    fn checkpoint_committed_state(&mut self) -> bool {
        if !std::mem::take(&mut self.pending_checkpoint) {
            return false;
        }
        let mut rt = self.rt.lock().unwrap();
        if rt.engine.pos() == 0 {
            return false;
        }
        let cache = self.cache.get_mut().unwrap();
        let mut capture = || {
            let view = rt.engine.state_view(rt.drafter.as_ref())?;
            bare_model::qwen4_batch::prepare_snapshot(cache, &view)?;
            // Explicit GiB caps use a fixed-size cache. Enforce the live host
            // floor here too, including memory outside --max-mem-gb.
            let host = HostMemInfo::read_proc_meminfo().map_err(|e| e.to_string())?;
            let (_, total, reserve) = rt.guard.resolve_profile_and_limits(&host);
            let floor = reserve.saturating_add(host.mem_total_bytes.saturating_sub(total));
            rt.guard
                .check_headroom_from_info(
                    &host,
                    floor,
                    bare_model::qwen4_batch::snapshot_peak_bytes(&view) as u64,
                )
                .map_err(|e| e.to_string())?;
            let snap = rt
                .engine
                .capture_snapshot(rt.drafter.as_ref(), cache.metadata().clone())?;
            cache.put(snap)
        };
        if let Err(error) = capture() {
            eprintln!("Qwen4 L1 snapshot skipped: {error}");
        }
        self.v2.as_mut().is_some_and(|v2| {
            v2.spill(&mut rt).unwrap_or_else(|e| {
                eprintln!("Qwen4 v2 spill failed: {e}");
                false
            })
        })
    }

    fn run_wire_stream(
        &mut self,
        params: &GenerateParams,
        wire: Option<&WireChat>,
        on_event: &mut dyn FnMut(StreamEvent) -> bool,
    ) -> Result<GenerateStats, String> {
        if !params.image_urls.is_empty() {
            return Err(MULTIMODAL_REJECT_MESSAGE.to_string());
        }
        // Flush any uncheckpointed state from direct callers that did not invoke `after_turn`
        // before potentially switching the active LoRA adapter.
        let _ = self.checkpoint_committed_state();
        let t_request = Instant::now();
        let effort = params.qwen4_reasoning_effort();
        // The echoed model id is returned by `resolve_requested_model`; the HTTP
        // layer captures the server's base id once, so only the active adapter
        // is needed here.
        let (active_lora, _echoed_model) =
            resolve_lora_request(&self.model_id, params.requested_model.as_deref(), &self.lora)?;
        let mut rt = self.rt.lock().unwrap();
        {
            let mut cache = self.cache.lock().unwrap();
            rt.lora_fp = activate_lora(&mut rt.engine, &self.lora, active_lora.as_deref(), |fp, tag| {
                cache.set_active_adapter(fp, tag);
            })?;
        }
        let (prompt, tools, required) = single_prompt(&self.text, params, wire)?;
        if prompt.is_empty() {
            return Err(String::from("empty Qwen4 prompt"));
        }

        // Full 6-component GPU prefix reuse: live resident prefix -> L1 snapshot -> `.bssd` L2.
        let cache_use = Qwen4CacheUse { min_trailing: 1, has_visual: false };
        let live_reuse = rt.engine.prefix_reuse_len(&prompt);
        let mut cached = live_reuse;
        let mut ssd_restored = false;
        {
            let mut cache = self.cache.lock().unwrap();
            let l1 = cache.best(&prompt, cache_use);
            let l1_len = l1.map_or(0, |(_, n)| n);
            let hit = if let Some(v2) = &mut self.v2 {
                if v2.identity.adapter_fp != rt.lora_fp {
                    v2.meta.reset_all();
                    v2.identity.adapter_fp = rt.lora_fp;
                    v2.sampler = None;
                    rt.engine.reset_caches()?;
                    cached = 0;
                }
                v2.best(&rt, &prompt)?
            } else {
                None
            };
            let l2_len = hit.as_ref().map_or(0, |h| h.matched_tokens);
            match choose_restore_source(cached, l1_len, l2_len) {
                RestoreSource::L2 => {
                    let hit = hit.expect("v2 hit");
                    let v2 = self.v2.as_mut().expect("v2 enabled");
                    match v2.restore(&mut rt, |store, source| {
                        if let Some(id) = hit.ckpt_id {
                            store.restore_by_selector(
                                V2Selector::Id(id),
                                source,
                                GuaranteeTier::KvRestore,
                                false,
                            )
                        } else {
                            store.restore_lru(
                                hit.lru_id.ok_or(StoreError::Invalid("missing LRU id"))?,
                                source,
                                GuaranteeTier::KvRestore,
                                false,
                            )
                        }
                    }) {
                        Ok(report) => {
                            cached = report.restored_tokens;
                            ssd_restored = true;
                        }
                        Err(e) => {
                            eprintln!("Qwen4 v2 restore failed: {e}");
                            cached = 0;
                        }
                    }
                }
                RestoreSource::L1 => {
                    if let Some(v2) = &mut self.v2 {
                        v2.meta.reset_all();
                        v2.resume = false;
                    }
                    let idx = l1.expect("L1 source requires an L1 hit").0;
                    let Qwen4Runtime { engine, drafter, .. } = &mut *rt;
                    if let Ok(mut view) = engine.state_view(drafter.as_ref()) {
                        // Keep the snapshot in L1: a repeated prompt hit restores the same
                        // bytes with no capture/copy of the ~3 GB state from the device.
                        let (tokens, hit) = cache.restore_retained(idx, &mut view)?;
                        engine.adopt_restored(tokens)?;
                        cached = hit;
                    }
                }
                RestoreSource::Live => {}
            }
        }
        if cached == 0 {
            rt.engine.reset_caches()?;
        }
        let reuse = rt.engine.prefix_reuse_len(&prompt);
        cached = reuse;
        let mut resume = None;
        if let Some(v2) = &mut self.v2 {
            invalidate_from_pos(&mut v2.meta, reuse);
            if std::mem::take(&mut v2.resume) && reuse == rt.engine.tokens().len() && !ssd_restored {
                resume = v2.sampler.take();
            }
            v2.sampler = None;
        }

        let mut stats = GenerateStats {
            prompt_tokens: prompt.len(),
            cached_tokens: cached,
            ssd_restored,
            finish_reason: "length".into(),
            ..GenerateStats::default()
        };
        if !on_event(StreamEvent::Start { prompt_tokens: prompt.len(), cached_tokens: cached }) {
            return Ok(stats);
        }

        let sampling = crate::sampling_params(params);
        let mut parser = Qwen4StreamParser::new(&tools, serve_tool_call_prefix(), effort != "off");
        let mut hold = Utf8Hold::default();
        let mut reasoning = Qwen4ReasoningCounter::new(effort != "off");
        let decode = |ids: &[u32]| self.text.decode(ids).ok();
        let tracer = match rt.drafter {
            Some(_) => Tracer::new(&self.tap, decode),
            None => Tracer::plain(&self.tap, decode),
        };
        let mut stops = VisibleStops::default();
        let mut invalid_call = None;
        let mut saw_call = false;
        let mut send = |ev| {
            if let StreamEvent::ToolCall { ref name, .. } = ev {
                saw_call = true;
                if !bare_model::qwen4_batch::allows_call(params.tool_choice.as_ref(), &tools, name) {
                    invalid_call = Some(format!("Qwen4 tool_choice disallows {name}"));
                    return false;
                }
            }
            tracer.observe(&ev);
            on_event(ev)
        };
        let on_event: &mut dyn FnMut(StreamEvent) -> bool =
            &mut |ev| stops.emit(ev, &sampling.stop, &mut send);
        let schema = match &params.response_format {
            ResponseFormat::Text => None,
            ResponseFormat::JsonObject => Some(Schema::object()),
            ResponseFormat::JsonSchema(v) => Some(Schema::compile(v)?),
        };
        let vocabulary = if schema.is_some() {
            Some(load_once(&mut self.vocabulary, || {
                TokenVocabulary::from_dir(&rt.model_dir)
            })?)
        } else {
            None
        };
        let mut out_ids = Vec::new();
        let mut first: Option<Instant> = None;
        let max_new = params
            .max_tokens
            .min(rt.max_seq_len.saturating_sub(prompt.len()));
        if max_new == 0 {
            return Err(format!(
                "prompt of {} tokens leaves no room in max_seq_len {}",
                prompt.len(),
                rt.max_seq_len
            ));
        }
        let spec_opts = SpecOptions {
            max_new_tokens: max_new,
            draft_steps: rt.opts.draft_steps,
        };
        let mut sampled = resume
            .filter(|_| schema.is_none() && rt.drafter.is_none())
            .and_then(|state| bare_model::qwen4_batch::resume_sampler(state, &sampling, &prompt[reuse..]));
        let gen = {
            let Qwen4Runtime { engine, drafter, .. } = &mut *rt;
            let eos_ids = engine.eos_token_ids().to_vec();
            if let Some(draft) = drafter.as_mut() {
                // Prefill all full 8192-token chunks before the final chunk in
                // cancellation-observable steps, skipping DFlash2 work outside the live
                // context ring while matching `chunks(QWEN4_MAX_PREFILL_B)` bit-for-bit.
                let window_start = dflash2_live_window_start(prompt.len(), draft.ctx_ring_len());
                let final_start = final_prefill_chunk_start(prompt.len(), reuse);
                let (cancelled, pre_chunk_ms) = stream_prefill_chunks(
                    &prompt,
                    reuse,
                    final_start,
                    |chunk| prefill_dflash2_chunk(&mut *engine, &mut *draft, chunk, window_start),
                    |n| on_event(StreamEvent::PrefillTokens(n)),
                )?;
                if cancelled {
                    stats.finish_reason = "cancelled".into();
                    stats.prefix_cache_hit = Some(cached > 0);
                    self.pending_checkpoint = true;
                    return Ok(stats);
                }
                let mut lookup = SuffixLookup::new(&prompt);
                let mut collect = |ids: &[u32]| {
                    out_ids.extend_from_slice(ids);
                    collect_events(
                        ids,
                        &eos_ids,
                        &self.text,
                        &mut parser,
                        &mut hold,
                        &mut reasoning,
                        &tracer,
                        on_event,
                        &mut stats,
                        &t_request,
                        &mut first,
                    )
                };
                if let (Some(schema), Some(vocab)) = (schema.as_ref(), vocabulary) {
                    let mut sampler = StructuredSampler::for_qwen4(schema, vocab, effort, sampling.seed)?;
                    let mut out = generate_dflash2_structured_stream(
                        engine, draft, &prompt, spec_opts, &sampling, &mut sampler,
                        &mut |event| {
                            if !on_event(StreamEvent::OutputTokens(1)) {
                                stats.finish_reason = "cancelled".into();
                                return false;
                            }
                            if first.is_none() {
                                first = Some(Instant::now());
                            }
                            if !emit_structured_reasoning(&event, &mut reasoning, on_event, &mut stats) {
                                return false;
                            }
                            let text = match event {
                                StructuredEvent::Reasoning(t) => Qwen4StreamEvent::Reasoning(t),
                                StructuredEvent::Content(t) => Qwen4StreamEvent::Content(t),
                                StructuredEvent::End => {
                                    stats.finish_reason = "stop".into();
                                    return false;
                                }
                                StructuredEvent::Boundary => {
                                    tracer.emitted(on_event);
                                    return true;
                                }
                            };
                            let sent = emit_server_event(text, on_event, &mut stats, &t_request);
                            tracer.emitted(on_event);
                            sent
                        },
                    )?;
                    out.generation.prefill_ms += pre_chunk_ms;
                    out_ids.extend_from_slice(&out.generation.token_ids);
                    stats.accept_rate_pct = Some(out.accepted as f64 / out.examined.max(1) as f64 * 100.0);
                    stats.mean_k = Some(out.generation.token_ids.len() as f64 / out.steps.max(1) as f64);
                    stats.accepted_per_round = out.accepted_per_round();
                    out.generation
                } else {
                    let mut out = if sampling.is_greedy() {
                        generate_dflash2_stream(
                            engine, draft, &prompt, spec_opts, Some(&mut lookup), &mut collect,
                        )?
                    } else {
                        generate_dflash2_sampled_with_lookup(
                            engine, draft, &prompt, spec_opts, &sampling, &mut lookup, &mut collect,
                        )?
                    };
                    out.generation.prefill_ms += pre_chunk_ms;
                    if stats.finish_reason != "cancelled"
                        && out.generation.token_ids.last().is_some_and(|t| engine.eos_token_ids().contains(t))
                    {
                        stats.finish_reason = "stop".into();
                    }
                    stats.accept_rate_pct = Some(out.accepted as f64 / out.examined.max(1) as f64 * 100.0);
                    stats.mean_k = Some(out.generation.token_ids.len() as f64 / out.steps.max(1) as f64);
                    stats.accepted_per_round = out.accepted_per_round();
                    out.generation
                }
            } else if let (Some(schema), Some(vocab)) = (schema.as_ref(), vocabulary) {
                let final_start = final_prefill_chunk_start(prompt.len(), reuse);
                let (cancelled, pre_chunk_ms) = stream_prefill_chunks(
                    &prompt,
                    reuse,
                    final_start,
                    |chunk| engine.prefill(chunk).map(|_| ()),
                    |n| on_event(StreamEvent::PrefillTokens(n)),
                )?;
                if cancelled {
                    stats.finish_reason = "cancelled".into();
                    stats.prefix_cache_hit = Some(cached > 0);
                    self.pending_checkpoint = true;
                    return Ok(stats);
                }
                let mut sampler = StructuredSampler::for_qwen4(schema, vocab, effort, sampling.seed)?;
                sampler.set_history(sampling.history(&prompt));
                let t_pre = Instant::now();
                let _ = engine.prefill(&prompt[final_start..])?;
                let prefill_ms = pre_chunk_ms + t_pre.elapsed().as_secs_f64() * 1000.0;
                let t_dec = Instant::now();
                let mut tokens = Vec::new();
                for step in 0..max_new {
                    let token = sampler.next(engine.logits(), engine.vocab_size(), &sampling)?;
                    tokens.push(token);
                    out_ids.push(token);
                    if !on_event(StreamEvent::OutputTokens(1)) {
                        stats.finish_reason = "cancelled".into();
                        break;
                    }
                    let event = sampler.accept(token)?;
                    if !emit_structured_reasoning(&event, &mut reasoning, on_event, &mut stats) {
                        break;
                    }
                    let delta = match event {
                        StructuredEvent::Reasoning(t) => Some(Qwen4StreamEvent::Reasoning(t)),
                        StructuredEvent::Content(t) => Some(Qwen4StreamEvent::Content(t)),
                        StructuredEvent::End => {
                            stats.finish_reason = "stop".into();
                            break;
                        }
                        StructuredEvent::Boundary => None,
                    };
                    if delta.is_some_and(|ev| !emit_server_event(ev, on_event, &mut stats, &t_request)) {
                        break;
                    }
                    tracer.token(token, false, on_event);
                    if step + 1 >= max_new || engine.pos() + 1 > engine.max_seq_len() {
                        break;
                    }
                    engine.decode_step(token)?;
                }
                let decode_ms = t_dec.elapsed().as_secs_f64() * 1000.0;
                let decode_tok_s = if tokens.len() > 1 && decode_ms > 0.0 {
                    (tokens.len() - 1) as f64 / (decode_ms / 1000.0)
                } else {
                    0.0
                };
                GenOutput { token_ids: tokens, prefill_ms, decode_ms, decode_tok_s }
            } else {
                let final_start = final_prefill_chunk_start(prompt.len(), reuse);
                let (cancelled, pre_chunk_ms) = stream_prefill_chunks(
                    &prompt,
                    reuse,
                    final_start,
                    |chunk| engine.prefill(chunk).map(|_| ()),
                    |n| on_event(StreamEvent::PrefillTokens(n)),
                )?;
                if cancelled {
                    stats.finish_reason = "cancelled".into();
                    stats.prefix_cache_hit = Some(cached > 0);
                    self.pending_checkpoint = true;
                    return Ok(stats);
                }
                let mut collect = |ids: &[u32]| {
                    out_ids.extend_from_slice(ids);
                    collect_events(
                        ids, &eos_ids, &self.text, &mut parser, &mut hold, &mut reasoning, &tracer, on_event,
                        &mut stats, &t_request, &mut first,
                    ) && !ids.iter().any(|id| eos_ids.contains(id))
                };
                let mut g = if self.v2.is_some() && !sampling.is_greedy() {
                    sampled_turn(
                        engine,
                        &prompt,
                        &prompt[final_start..],
                        max_new,
                        &sampling,
                        &mut sampled,
                        &mut collect,
                    )?
                } else {
                    generate_stream_after(
                        engine,
                        &prompt[..final_start],
                        &prompt[final_start..],
                        max_new,
                        &sampling,
                        &mut collect,
                    )?
                };
                g.prefill_ms += pre_chunk_ms;
                if stats.finish_reason != "cancelled" && g.token_ids.last().is_some_and(|t| eos_ids.contains(t)) {
                    stats.finish_reason = "stop".into();
                }
                g
            }
        };
        if stats.finish_reason != "cancelled" {
            let rest = hold.flush(&self.text).map(|rest| parser.push(&rest)).unwrap_or_default();
            for ev in rest.into_iter().chain(parser.finish()) {
                if matches!(ev, Qwen4StreamEvent::ToolCall { .. }) {
                    stats.finish_reason = "tool_calls".into();
                }
                if !emit_server_event(ev, on_event, &mut stats, &t_request) {
                    break;
                }
            }
        }
        // A stop string ends the turn like a cancellation, but `finish` reports it as "stop".
        // The engine may then hold accepted draft tokens that were never emitted.
        let interrupted = stats.finish_reason == "cancelled";
        stops.finish(&mut stats, &mut send);
        tracer.finish(&mut send);
        if let Some(error) = invalid_call {
            return Err(error);
        }
        if saw_call && stats.finish_reason != "cancelled" {
            stats.finish_reason = "tool_calls".into();
        }
        if required && !matches!(stats.finish_reason.as_str(), "tool_calls" | "cancelled") {
            return Err("Qwen4 finished without the requested tool call".into());
        }
        if let Some(t_first) = first {
            stats
                .ttft_ms
                .get_or_insert_with(|| t_first.duration_since(t_request).as_secs_f64() * 1000.0);
        }
        stats.completion_tokens = gen.token_ids.len();
        stats.decode_tok_s = (gen.decode_tok_s > 0.0).then_some(gen.decode_tok_s);
        stats.reasoning_tokens = Some(reasoning.count());
        stats.prefix_cache_hit = Some(cached > 0);
        stats.ssd_spilled = false;
        if let Some(v2) = &mut self.v2 {
            if !interrupted && stats.finish_reason != "cancelled" {
                commit_output(&mut rt, &prompt, &gen.token_ids)?;
                v2.sampler = if sampling.is_greedy() && schema.is_none() {
                    Some(greedy_sampler(&sampling, &prompt)?)
                } else {
                    sampled
                };
            }
        }
        drop(rt);
        self.pending_checkpoint = true;
        Ok(stats)
    }
}

impl Drop for Qwen4ServeBackend {
    fn drop(&mut self) {
        let _ = self.checkpoint_committed_state();
    }
}

/// Monotonic serve request counter. Tool-call IDs are `<prefix>-<index>`, so a per-request
/// prefix keeps IDs unique across turns (clients such as Hermes key results by ID).
static SERVE_REQUEST_SEQ: AtomicU64 = AtomicU64::new(0);

fn next_serve_request() -> u64 {
    SERVE_REQUEST_SEQ.fetch_add(1, Ordering::Relaxed) + 1
}

/// Per-process boot nonce folded into served tool-call IDs so clients that persist
/// conversation transcripts across `bare serve` restarts (such as Hermes) never see
/// duplicate IDs when `SERVE_REQUEST_SEQ` restarts from 1.
fn serve_boot_nonce() -> u64 {
    static NONCE: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *NONCE.get_or_init(|| {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos() as u64)
            .unwrap_or(0);
        nanos ^ ((std::process::id() as u64).rotate_left(32))
    })
}

/// Tool-call ID prefix for one serve request: `qwen4-serve-{nonce}-r{n}`.
fn serve_tool_call_prefix() -> String {
    format!("qwen4-serve-{:x}-r{}", serve_boot_nonce(), next_serve_request())
}

impl InferenceBackend for Qwen4ServeBackend {
    checkpoint_methods!();
    fn set_xray_active(&mut self, active: Arc<AtomicUsize>) {
        self.tap = Tap::new(active);
        if let Some(drafter) = &mut self.rt.get_mut().unwrap().drafter {
            drafter.tap = self.tap.clone();
        }
    }

    fn reports_xray(&self) -> bool {
        true
    }

    fn set_prefill_counter(&mut self, counter: Arc<AtomicU64>) {
        self.rt.get_mut().unwrap().engine.set_prefill_counter(counter);
    }

    fn model_id(&self) -> &str {
        &self.model_id
    }

    fn listed_models(&self) -> Vec<ServedModelInfo> {
        listed_lora_models(&self.model_id, &self.lora)
    }

    fn resolve_requested_model(&self, requested: Option<&str>) -> Result<String, String> {
        resolve_lora_request(&self.model_id, requested, &self.lora).map(|(_, echoed)| echoed)
    }

    fn worker_start(&mut self) {
        let _ = bare_runtime::affinity::pin_current_thread_to_p_cores();
    }

    fn vmm_stats(&self) -> Option<bare_server::VmmMetricsSnapshot> {
        let rt = self.rt.lock().unwrap_or_else(|e| e.into_inner());
        rt.engine
            .vmm_stats()
            .map(|stats| vmm_metrics_snapshot(stats, rt.engine.vmm_denied_total()))
    }

    fn after_turn(&mut self) -> bool {
        self.checkpoint_committed_state()
    }

    fn multimodal_rejection(&self) -> Option<&'static str> {
        Some(MULTIMODAL_REJECT_MESSAGE)
    }

    fn request_validator(&self) -> bare_server::RequestValidator {
        let has_chat = matches!(self.text, Qwen4Text::Real(_));
        Arc::new(move |params| {
            validate_qwen4_choice(params)?;
            if !has_chat
                && params
                    .tool_choice
                    .as_ref()
                    .is_some_and(|c| c == "required" || c.is_object())
            {
                return Err("Qwen4 cannot enforce tool_choice without a chat tokenizer".into());
            }
            Ok(())
        })
    }

    fn uses_ordered_chat(&self) -> bool {
        true
    }

    fn count_wire_tokens(
        &mut self,
        params: &GenerateParams,
        wire: Option<&WireChat>,
    ) -> Result<usize, String> {
        Ok(single_prompt(&self.text, params, wire)?.0.len())
    }

    fn count_tokens(&mut self, params: &GenerateParams) -> Result<usize, String> {
        self.count_wire_tokens(params, None)
    }

    fn validate_response_format(format: &ResponseFormat) -> Result<(), String> {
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
        self.run_wire_stream(params, wire, on_event)
    }

    fn generate_stream(
        &mut self,
        params: &GenerateParams,
        on_event: &mut dyn FnMut(StreamEvent) -> bool,
    ) -> Result<GenerateStats, String> {
        self.run_wire_stream(params, None, on_event)
    }
}

fn emit_server_event(
    event: Qwen4StreamEvent,
    on_event: &mut dyn FnMut(StreamEvent) -> bool,
    stats: &mut GenerateStats,
    t_request: &Instant,
) -> bool {
    let mapped = match event {
        Qwen4StreamEvent::Reasoning(text) => StreamEvent::Reasoning(text),
        Qwen4StreamEvent::Content(text) => StreamEvent::Content(text),
        Qwen4StreamEvent::ToolCall { index, id, name, arguments } => {
            StreamEvent::ToolCall { index, id, name, arguments }
        }
    };
    stats.ttft_ms.get_or_insert_with(|| t_request.elapsed().as_secs_f64() * 1000.0);
    if on_event(mapped) {
        true
    } else {
        stats.finish_reason = "cancelled".into();
        false
    }
}

/// Counts one structured-sampler token toward reasoning and reports the new total.
/// Every token up to the sampler's `</think>` boundary is reasoning.
fn emit_structured_reasoning(
    event: &StructuredEvent,
    reasoning: &mut Qwen4ReasoningCounter,
    on_event: &mut dyn FnMut(StreamEvent) -> bool,
    stats: &mut GenerateStats,
) -> bool {
    if !matches!(event, StructuredEvent::Reasoning(_) | StructuredEvent::Boundary) {
        return true;
    }
    reasoning.push_reasoning();
    if on_event(StreamEvent::ReasoningTokens(reasoning.count())) {
        true
    } else {
        stats.finish_reason = "cancelled".into();
        false
    }
}

#[allow(clippy::too_many_arguments)]
fn collect_events(
    ids: &[u32],
    eos_ids: &[u32],
    text: &Qwen4Text,
    parser: &mut Qwen4StreamParser<'_>,
    hold: &mut Utf8Hold,
    reasoning: &mut Qwen4ReasoningCounter,
    tracer: &Tracer<'_>,
    on_event: &mut dyn FnMut(StreamEvent) -> bool,
    stats: &mut GenerateStats,
    t_request: &Instant,
    first: &mut Option<Instant>,
) -> bool {
    if ids.is_empty() {
        // A proposal is about to be verified.
        tracer.poll(on_event);
        return true;
    }
    if !on_event(StreamEvent::OutputTokens(ids.len())) {
        stats.finish_reason = "cancelled".into();
        return false;
    }
    if first.is_none() {
        *first = Some(Instant::now());
    }
    // Count before decoding so the total precedes the text it covers.
    let mut advanced = false;
    for &id in ids {
        advanced |= reasoning.push(id);
    }
    if advanced && !on_event(StreamEvent::ReasoningTokens(reasoning.count())) {
        stats.finish_reason = "cancelled".into();
        return false;
    }
    let visible: Vec<u32> = ids
        .iter()
        .copied()
        .filter(|id| !eos_ids.contains(id))
        .collect();
    if !visible.is_empty() {
        if let Some(delta) = hold.push(text, &visible) {
            for ev in parser.push(&delta) {
                if !emit_server_event(ev, on_event, stats, t_request) {
                    return false;
                }
            }
        }
    }
    for &id in ids {
        tracer.token(id, parser.in_tool_call(), on_event);
    }
    true
}

// ---------------------------------------------------------------------------------------
// Wave 2: multi-lane, per-request LoRA Qwen4 HTTP backend
// ---------------------------------------------------------------------------------------

fn qwen4_schema(format: &ResponseFormat) -> Result<Option<Schema>, String> {
    match format {
        ResponseFormat::Text => Ok(None),
        ResponseFormat::JsonObject => Ok(Some(Schema::object())),
        ResponseFormat::JsonSchema(value) => Schema::compile(value).map(Some),
    }
}

fn qwen4_messages_json(params: &GenerateParams, wire: Option<&WireChat>) -> String {
    if let Some(wire) = wire {
        return wire.messages_json.clone();
    }
    if !params.messages.is_empty() {
        // Serialize the borrowed values instead of deep-cloning the whole history
        // into a temporary Array. Value serialization is infallible here.
        return serde_json::to_string(&params.messages)
            .expect("serializing serde_json values cannot fail");
    }
    serde_json::json!([{"role":"user","content":params.prompt}]).to_string()
}

fn qwen4_stats(stats: Qwen4ServingStats) -> GenerateStats {
    GenerateStats {
        prompt_tokens: stats.prompt_tokens,
        cached_tokens: stats.cached_tokens,
        ssd_spilled: stats.ssd_spilled,
        ssd_restored: stats.ssd_restored,
        completion_tokens: stats.completion_tokens,
        finish_reason: stats.finish_reason.to_owned(),
        stop_sequence: stats.stop_sequence,
        ttft_ms: stats.ttft_ms,
        decode_tok_s: stats.decode_tok_s,
        accept_rate_pct: stats.accept_rate_pct,
        mean_k: stats.mean_k,
        accepted_per_round: stats.accepted_per_round,
        prefix_cache_hit: Some(stats.cached_tokens > 0),
        reasoning_tokens: stats.reasoning_tokens,
        solospec: None,
    }
}

/// Wave 2 multi-lane Qwen4 backend: one paged lane per concurrent request, with
/// `requested_adapter` resolved independently for every job.
pub struct Qwen4MultiLaneServeBackend {
    dir: Option<PathBuf>,
    inner: Qwen4ServingBackend,
    model_id: String,
    lora: LoraCliConfig,
    max_lanes: usize,
    draft_steps: usize,
    watchers: Arc<AtomicUsize>,
}

impl Qwen4MultiLaneServeBackend {
    pub fn heterogeneous() -> bool {
        true
    }

    /// `Ok(None)` selects single-lane serving for a single lane or a synthetic
    /// byte-tokenizer checkpoint. Propagate failures to load requested lanes.
    pub fn load_http_multilane(
        model_dir: &Path,
        model_id: String,
        opts: &Qwen4CliOptions,
        prefix_cache_ram_percent: u8,
    ) -> Result<Option<Self>, String> {
        if opts.lanes <= 1 {
            return Ok(None);
        }
        bare_model::qwen4_batch::validate_paged_lanes(opts.lanes)?;
        if !has_tokenizer(model_dir) {
            eprintln!("note: Qwen4 synthetic byte-tokenizer checkpoint; using single-lane backend");
            return Ok(None);
        }
        let cfg = Qwen4Config::from_dir(model_dir)?;
        let guard = MemoryGuard::new(MemoryGuardConfig {
            max_mem_bytes: opts.max_mem_gb.map(|gb| gb * GIB),
            os_reserve_bytes: opts.os_reserve_gb.map(|gb| gb * GIB),
        });
        let max_seq_len = plan_max_seq_len(model_dir, &cfg, opts, &guard)?;
        startup::report(LoadEvent::Context(max_seq_len));
        let lora = LoraCliConfig::build(&opts.lora_flags, false)?;
        let drafter_dir = resolve_drafter_dir(model_dir, opts)?;
        let shortlist = if opts.no_shortlist {
            None
        } else {
            startup::step(Step::Shortlist);
            let shortlist = DraftShortlist::for_qwen4(model_dir, opts.shortlist_len.min(cfg.vocab_size))?;
            startup::report(LoadEvent::Shortlist(shortlist.token_ids().len()));
            Some(shortlist)
        };
        startup::step(Step::Weights);
        let config = v2_config(opts);
        let lanes = Qwen4Engine::load_paged_lanes_for_cache(
            model_dir,
            0,
            opts.lanes,
            max_seq_len,
            opts.fp8_dense,
            ExpertMode::W4A4,
            drafter_dir.as_deref(),
            shortlist.as_ref(),
            &lora.specs,
            lora.merge,
            &guard,
            opts.exec_mode,
            config.is_some(),
        )?;
        startup::step(Step::Cache);
        let tap_layer_ids = match &drafter_dir {
            Some(dir) => DFlash2Config::from_dir(dir)?.target_layer_ids,
            None => Vec::new(),
        };
        let meta = Qwen4CacheMetadata {
            checkpoint_fingerprint: cache_fingerprint(model_dir, opts.exec_mode)?,
            fp8_dense: opts.fp8_dense,
            w4a4_experts: true,
            tap_layer_ids,
            tap_mode: 0,
        };
        let dir = config.as_ref().map(|cfg| cfg.dir.clone());
        let id = identity(&meta, opts, drafter_dir.as_deref(), [0; 16])?;
        let v2 = config
            .map(V2Store::open_with_config)
            .transpose()
            .map_err(|e| e.to_string())?;
        let host = HostMemInfo::read_proc_meminfo().map_err(|error| error.to_string())?;
        let cache = Qwen4PrefixCache::for_paged_serving(
            &guard,
            &host,
            prefix_cache_ram_percent,
            meta,
            None,
        )?;
        let budget = cache.capacity_bytes() as u64;
        startup::report(LoadEvent::CacheBytes(budget));
        startup::diagnostic(
            || format!("Qwen4 RAM prefix cache: {:.2} GiB budget (--prefix-cache-ram-percent {prefix_cache_ram_percent})", budget as f64 / GIB as f64),
            |size| format!("Qwen4 RAM prefix cache: {} budget ({prefix_cache_ram_percent}%)", size(budget)),
        );
        let mut factory_lanes = lanes.into_iter();
        let mut inner = Qwen4ServingBackend::from_factory(model_dir, opts.lanes, Some(cache), |_| {
            factory_lanes
                .next()
                .ok_or_else(|| String::from("Qwen4 lane factory exhausted"))
        })?;
        inner.enable_paged_boundaries(id.clone());
        if let Some(store) = v2 {
            inner.enable_checkpoints(store, id);
        }
        Ok(Some(Self {
            dir,
            inner,
            model_id,
            lora,
            max_lanes: opts.lanes,
            draft_steps: opts.draft_steps,
            watchers: Arc::default(),
        }))
    }
}

impl BatchInferenceBackend for Qwen4MultiLaneServeBackend {
    checkpoint_methods!();
    fn set_xray_active(&mut self, active: Arc<AtomicUsize>) {
        self.watchers = active.clone();
        self.inner.set_xray_active(active);
    }

    fn reports_xray(&self) -> bool {
        true
    }

    fn model_id(&self) -> &str {
        &self.model_id
    }

    fn listed_models(&self) -> Vec<ServedModelInfo> {
        listed_lora_models(&self.model_id, &self.lora)
    }

    fn resolve_requested_model(&self, requested: Option<&str>) -> Result<String, String> {
        resolve_lora_request(&self.model_id, requested, &self.lora).map(|(_, echoed)| echoed)
    }

    fn supports_heterogeneous_models(&self) -> bool {
        Self::heterogeneous()
    }

    fn request_validator(&self) -> bare_server::RequestValidator {
        Arc::new(|params| validate_qwen4_choice(params))
    }

    fn uses_ordered_chat(&self) -> bool {
        true
    }

    fn multimodal_rejection(&self) -> Option<&'static str> {
        Some(MULTIMODAL_REJECT_MESSAGE)
    }

    fn validate_response_format(format: &ResponseFormat) -> Result<(), String> {
        qwen4_schema(format).map(|_| ())
    }

    fn max_batch_size(&self) -> usize {
        self.max_lanes
    }

    fn worker_start(&mut self) {
        Qwen4ServingBackend::pin_worker_to_performance_cores();
    }

    fn vmm_stats(&self) -> Option<bare_server::VmmMetricsSnapshot> {
        self.inner
            .vmm_stats()
            .map(|stats| vmm_metrics_snapshot(stats, self.inner.vmm_denied_total()))
    }

    fn run_batch(&mut self, jobs: Vec<BatchRequest>) {
        self.run_batch_joinable(jobs, &mut |_, _| None);
    }

    fn run_batch_joinable(
        &mut self,
        jobs: Vec<BatchRequest>,
        next: &mut dyn FnMut(&Self, std::time::Duration) -> Option<BatchRequest>,
    ) {
        let this = &*self;
        let admit = |job: BatchRequest| {
            if job.count_only {
                let chat = ChatRequest::new(&job.params, job.wire.as_ref());
                job.finish_count(this.inner.count_tokens(&chat.request(&job.params)));
                return Vec::new();
            }
            job.defer_choices();
            let job = Arc::new(job);
            (0..job.choices).map(|i| (job.clone(), i)).collect()
        };
        dispatch_qwen4(
            this.max_lanes,
            jobs.into_iter().flat_map(admit).collect(),
            |wait| next(this, wait).map(admit),
            |(job, index), idle| {
                if !job.dispatch_choice(index) {
                    job.cancel_choice(index);
                    return None;
                }
                let params = job.choice_params_cow(index);
                let prepared = (|| {
                    if !params.image_urls.is_empty() {
                        return Err(MULTIMODAL_REJECT_MESSAGE.to_owned());
                    }
                    validate_qwen4_choice(&params)?;
                    let (adapter, _) =
                        resolve_lora_request(&this.model_id, params.requested_model.as_deref(), &this.lora)?;
                    let chat = ChatRequest::new(&params, job.wire.as_ref());
                    let plan = this.inner.prepare(&chat.request(&params))?;
                    let lane = this.inner.preferred_lane(idle, &plan, adapter.as_deref());
                    Ok((lane, (job.clone(), index, chat, plan, adapter)))
                })();
                match prepared {
                    Ok(work) => Some(work),
                    Err(error) => {
                        job.finish(index, Err(error));
                        None
                    }
                }
            },
            |lane, (job, index, chat, plan, adapter)| {
                let result = this.serve_choice(lane, &job, index, chat, plan, adapter.as_deref());
                job.finish(index, result);
            },
        );
    }
}

impl Qwen4MultiLaneServeBackend {
    fn serve_choice(
        &self,
        lane: usize,
        job: &BatchRequest,
        choice: usize,
        chat: ChatRequest,
        plan: PromptPlan,
        adapter: Option<&str>,
    ) -> Result<GenerateStats, String> {
        let params = job.choice_params_cow(choice);
        let schema = qwen4_schema(&params.response_format)?;
        let id = serve_tool_call_prefix();
        let request = Qwen4ServeRequest {
            id: &id,
            schema: schema.as_ref(),
            draft_steps: self.draft_steps,
            requested_adapter: adapter,
            ..chat.request(&params)
        };
        let tokenizer = self.inner.tokenizer();
        let tap = Tap::new(self.watchers.clone());
        let tracer = Tracer::new(&tap, move |ids: &[u32]| tokenizer.decode(ids).ok());
        let mut emit = move |event| {
            let mut send = |ev: StreamEvent| {
                tracer.observe(&ev);
                job.event(choice, ev)
            };
            let mapped = match event {
                Qwen4ServingEvent::Proposal(proposal) => {
                    tap.publish(|| proposal);
                    tracer.poll(&mut send);
                    return true;
                }
                Qwen4ServingEvent::Token { id, in_tool } => {
                    tracer.token(id, in_tool, &mut send);
                    return true;
                }
                Qwen4ServingEvent::Finished => {
                    tracer.finish(&mut send);
                    return true;
                }
                Qwen4ServingEvent::Start {
                    prompt_tokens,
                    cached_tokens,
                } => StreamEvent::Start {
                    prompt_tokens,
                    cached_tokens,
                },
                Qwen4ServingEvent::OutputTokens(tokens) => StreamEvent::OutputTokens(tokens),
                Qwen4ServingEvent::PrefillTokens(tokens) => StreamEvent::PrefillTokens(tokens),
                Qwen4ServingEvent::ReasoningTokens(tokens) => StreamEvent::ReasoningTokens(tokens),
                Qwen4ServingEvent::Reasoning(text) => StreamEvent::Reasoning(text),
                Qwen4ServingEvent::Content(text) => StreamEvent::Content(text),
                Qwen4ServingEvent::ToolCall {
                    index,
                    id,
                    name,
                    arguments,
                } => StreamEvent::ToolCall {
                    index,
                    id,
                    name,
                    arguments,
                },
            };
            send(mapped)
        };
        let result = self.inner.serve_prepared(
            lane,
            Qwen4ServeJob {
                request,
                on_event: &mut emit,
            },
            plan,
            true,
            &|| job.is_cancelled(),
        )?;
        Ok(qwen4_stats(result))
    }
}

/// Helper used by chat_cli.rs to construct the direct (no HTTP) backend.
pub fn load_serve_backend(
    model_dir: &Path,
    model_id: String,
    opts: &Qwen4CliOptions,
) -> Result<(Qwen4ServeBackend, usize), String> {
    let backend = Qwen4ServeBackend::load(model_dir, model_id, opts)?;
    let max_seq_len = backend.max_seq_len();
    Ok((backend, max_seq_len))
}

/// Helper used by `bare serve` (`auto_default = false` unless `--default-lora` or `--lora-merge` is set).
pub fn load_http_serve_backend(
    model_dir: &Path,
    model_id: String,
    opts: &Qwen4CliOptions,
) -> Result<(Qwen4ServeBackend, usize), String> {
    let backend = Qwen4ServeBackend::load_for_http(model_dir, model_id, opts)?;
    let max_seq_len = backend.max_seq_len();
    Ok((backend, max_seq_len))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn checkpoint_tiers_and_selectors() {
        for tier in [
            CheckpointTierDto::ContextOnly,
            CheckpointTierDto::KvRestore,
            CheckpointTierDto::BitwiseContinuation,
        ] {
            assert_eq!(wire_tier(model_tier(tier)), tier);
        }
        assert!(matches!(
            selector(&CheckpointSelectorDto::Id(0)),
            Err(CheckpointError::NotFound(_))
        ));
        assert!(matches!(
            selector(&CheckpointSelectorDto::Id(7)),
            Ok(V2Selector::Id(CkptId(7)))
        ));
        assert!(matches!(
            selector(&CheckpointSelectorDto::Tag("../bad".into())),
            Err(CheckpointError::InvalidTag(_))
        ));
        let tag = CheckpointSelectorDto::Tag("test".into());
        assert!(matches!(selector(&tag), Ok(V2Selector::Tag("test"))));
        let opts = Qwen4CliOptions::default();
        assert!(opts.save_checkpoint.is_none() && opts.restore_checkpoint.is_none());
    }

    #[test]
    fn every_store_error_has_an_http_category() {
        use bare_model::prefix_cache::ssd_cache::{lock::LockError, page_state::PageStateError};
        use CheckpointError as E;
        use FormatError as F;
        use IndexError as I;
        use StoreError as S;
        let io = || std::io::Error::other("disk");
        for e in [
            S::Io(io()),
            S::Format(F::Io(io())),
            S::Index(I::Io(io())),
            S::Source("copy".into()),
        ] {
            assert!(matches!(checkpoint_error(e), E::Io(_)));
        }
        for e in [
            S::Lock(LockError::AlreadyLocked("dir".into())),
            S::Index(I::StoreLocked),
            S::Index(I::NeedsRecovery),
            S::Index(I::CommitOutcomeUnknown("unknown".into())),
            S::Index(I::SegmentInUse(1)),
        ] {
            assert!(matches!(checkpoint_error(e), E::Busy(_)));
        }
        for e in [
            F::BadMagic,
            F::UnsupportedVersion,
            F::NonZeroReserved,
            F::Truncated,
            F::TrailingBytes,
            F::InvalidField("tag"),
            F::CrcMismatch,
            F::Sha256Mismatch,
        ] {
            assert!(matches!(checkpoint_error(e.into()), E::Integrity(_)));
        }
        for e in [
            S::Invalid("bad state"),
            S::Index(I::CorruptLog("log".into())),
            S::Index(I::InvalidState("state".into())),
            S::Page(PageStateError::ZeroSegUid),
            S::Index(I::DurableManifestInvalid {
                ckpt_id: 1,
                reason: "sha".into(),
            }),
        ] {
            assert!(matches!(checkpoint_error(e), E::Integrity(_)));
        }
        assert!(matches!(
            checkpoint_error(I::CheckpointNotFound.into()),
            E::NotFound(_)
        ));
        assert!(matches!(
            checkpoint_error(I::InvalidTag("..".into()).into()),
            E::InvalidTag(_)
        ));
        assert!(matches!(
            checkpoint_error(S::Invalid("bitwise save requires exact mode and sampler")),
            E::Incompatible(_)
        ));
        for reason in ["tier", "spec"] {
            assert!(matches!(
                checkpoint_error(
                    F::Incompatible {
                        reason: reason.into()
                    }
                    .into()
                ),
                E::Incompatible(_)
            ));
        }
    }

    struct CpuHost(Option<(Mutex<V2Store>, PathBuf)>);
    impl CheckpointHost for CpuHost {
        fn storage(&self) -> Option<(&Mutex<V2Store>, &Path)> {
            self.0.as_ref().map(|(store, dir)| (store, dir.as_path()))
        }
        fn save_live(&mut self, _: Option<&str>, _: GuaranteeTier) -> StoreResult<V2SaveReport> {
            require_committed(&[])?;
            unreachable!()
        }
        fn restore_live(
            &mut self,
            _: V2Selector<'_>,
            _: GuaranteeTier,
            _: bool,
        ) -> StoreResult<V2RestoreReport> {
            unreachable!()
        }
    }
    impl InferenceBackend for CpuHost {
        checkpoint_methods!();
        fn model_id(&self) -> &str {
            "test"
        }
        fn generate_stream(
            &mut self,
            _: &GenerateParams,
            _: &mut dyn FnMut(StreamEvent) -> bool,
        ) -> Result<GenerateStats, String> {
            unreachable!()
        }
    }

    #[test]
    fn disabled_checkpoint_methods_and_empty_state() {
        use InferenceBackend as Backend;
        let mut host = CpuHost(None);
        let sel = CheckpointSelectorDto::Id(1);
        let save = SaveCheckpointRequest {
            tag: None,
            tier: CheckpointTierDto::KvRestore,
            pin: true,
        };
        let restore = RestoreCheckpointRequest {
            selector: sel.clone(),
            min_tier: CheckpointTierDto::KvRestore,
            allow_context_fallback: false,
        };
        assert_eq!(
            Backend::save_checkpoint(&mut host, &save),
            Err(CheckpointError::Unsupported)
        );
        assert_eq!(
            Backend::restore_checkpoint(&mut host, &restore),
            Err(CheckpointError::Unsupported)
        );
        assert_eq!(
            Backend::verify_checkpoint(&host, &sel),
            Err(CheckpointError::Unsupported)
        );
        assert_eq!(
            Backend::list_checkpoints(&host),
            Err(CheckpointError::Unsupported)
        );
        assert_eq!(
            Backend::unpin_checkpoint(&mut host, &sel),
            Err(CheckpointError::Unsupported)
        );
        let path = std::env::temp_dir().join(format!("q4-admin-{}", std::process::id()));
        std::fs::create_dir(&path).unwrap();
        host.0 = Some((Mutex::new(V2Store::open(&path).unwrap()), path.clone()));
        assert!(matches!(
            Backend::save_checkpoint(&mut host, &save),
            Err(CheckpointError::NotFound(_))
        ));
        assert!(Backend::list_checkpoints(&host).unwrap().is_empty());
        drop(host);
        std::fs::remove_dir_all(path).unwrap();
    }

    // CUDA graph capture on a blocking stream conflicts with concurrent legacy-stream
    // copies in the shared primary context (CUDA_ERROR_STREAM_CAPTURE_IMPLICIT).
    // Serialize tests that load or run a model on the GPU.
    static GPU: Mutex<()> = Mutex::new(());

    fn plan_max_seq_len_from_budget(
        total: u64,
        reserve: u64,
        weights: u64,
        draft: u64,
        lanes: usize,
        requested: usize,
        limit: usize,
    ) -> Result<usize, String> {
        check_context(
            MemoryGuard::qwen4_budget(total, reserve, weights, draft, lanes),
            requested,
            limit,
        )
    }

    #[test]
    #[ignore = "set BARE_QWEN4_NATIVE_DIR and BARE_QWEN4_EXTERNAL_DRAFT; requires CUDA"]
    fn native_external_draft_capture_uses_loaded_checkpoint_identity() {
        let _gpu = GPU.lock().unwrap_or_else(|e| e.into_inner());
        let dir = PathBuf::from(std::env::var_os("BARE_QWEN4_NATIVE_DIR").unwrap());
        assert!(dir.join("tiktoken.model").is_file());
        assert!(!dir.join("tokenizer.json").exists());
        assert!(!dir.join("tokenizer-compat/tokenizer.json").exists());
        assert!(!dir.join("Dflash2").exists());
        let opts = Qwen4CliOptions {
            drafter: Some(std::env::var_os("BARE_QWEN4_EXTERNAL_DRAFT").unwrap().into()),
            max_seq_len: Some(512),
            ..Default::default()
        };
        let mut backend = Qwen4ServeBackend::load(&dir, "native".into(), &opts).unwrap();
        let ids = backend.text.encode("hello world<|im_end|>").unwrap();
        assert_eq!(ids, [14556, 1814, 248046]);
        let rt = backend.rt.get_mut().unwrap();
        assert!(rt.cfg.native_fp8_projections > 0);
        prefill_dflash2_chunk(&mut rt.engine, rt.drafter.as_mut().unwrap(), &ids, 0).unwrap();
        // Simulate the checkpoint directory being moved after loading.
        rt.model_dir = dir.join("no-longer-present");
        backend.pending_checkpoint = true;
        backend.checkpoint_committed_state();
        assert_eq!(backend.cache.get_mut().unwrap().stored_slots(), 1);
    }

    #[test]
    fn l1_wins_every_tie_with_the_slow_l2_tier() {
        use RestoreSource::*;
        // Equal-length L1/L2 hits happen after every checkpoint: RAM must win.
        assert_eq!(choose_restore_source(0, 4096, 4096), L1);
        assert_eq!(choose_restore_source(100, 4096, 4096), L1);
        // L2 is only chosen when it is strictly better than both alternatives.
        assert_eq!(choose_restore_source(100, 2048, 4096), L2);
        assert_eq!(choose_restore_source(4096, 2048, 4096), Live);
        assert_eq!(choose_restore_source(0, 4096, 2048), L1);
        assert_eq!(choose_restore_source(8192, 4096, 2048), Live);
        assert_eq!(choose_restore_source(0, 0, 0), Live);
    }

    #[test]
    fn final_prefill_chunk_start_matches_exact_8k_chunk_boundaries() {
        for reuse in [0, 1, 5, 2048, 8192, 50_000] {
            for suffix in [0, 1, 2, 2048, 8191, 8192, 8193, 16_384, 16_385, 50_000] {
                let len = reuse + suffix;
                let final_start = final_prefill_chunk_start(len, reuse);
                let streamed: Vec<usize> = (reuse..final_start)
                    .step_by(QWEN4_MAX_PREFILL_B)
                    .map(|s| (s + QWEN4_MAX_PREFILL_B).min(final_start) - s)
                    .chain((final_start < len).then_some(len - final_start))
                    .collect();
                let reference: Vec<usize> = (0..suffix)
                    .step_by(QWEN4_MAX_PREFILL_B)
                    .map(|s| (s + QWEN4_MAX_PREFILL_B).min(suffix) - s)
                    .collect();
                assert_eq!(streamed, reference, "reuse={reuse} suffix={suffix}");
            }
        }
    }

    #[test]
    fn stream_prefill_chunks_stops_at_the_first_disconnect() {
        let prompt: Vec<u32> = (0..30_000).collect();
        let final_start = final_prefill_chunk_start(prompt.len(), 0);
        let mut prefilled = Vec::new();
        let mut events = Vec::new();
        let (cancelled, elapsed_ms) = stream_prefill_chunks(
            &prompt,
            0,
            final_start,
            |chunk| {
                prefilled.push(chunk.len());
                Ok(())
            },
            |n| {
                events.push(n);
                events.len() < 2 // disconnect after the second chunk
            },
        )
        .unwrap();
        assert!(cancelled);
        assert!(elapsed_ms >= 0.0);
        assert_eq!(prefilled, vec![QWEN4_MAX_PREFILL_B, QWEN4_MAX_PREFILL_B]);
        assert_eq!(prefilled, events);
        assert!(prefilled.iter().sum::<usize>() < final_start);
    }

    #[test]
    fn serve_tool_call_ids_are_unique_across_requests() {
        let call = "<tool_call>\n<function=x>\n</function>\n</tool_call>";
        let ids: Vec<String> = (0..3)
            .map(|_| {
                let mut parser = Qwen4StreamParser::new(&[], serve_tool_call_prefix(), false);
                let mut events = parser.push(call);
                events.extend(parser.finish());
                match events.as_slice() {
                    [Qwen4StreamEvent::ToolCall { id, index: 0, .. }] => id.clone(),
                    other => panic!("expected one tool call, got {other:?}"),
                }
            })
            .collect();
        let expected_prefix = format!("qwen4-serve-{:x}-r", serve_boot_nonce());
        for id in &ids {
            let n = id
                .strip_prefix(&expected_prefix)
                .and_then(|rest| rest.strip_suffix("-0"))
                .and_then(|n| n.parse::<u64>().ok());
            assert!(n.is_some_and(|n| n > 0), "{id}");
        }
        assert!(ids[0] != ids[1] && ids[1] != ids[2] && ids[0] != ids[2], "{ids:?}");
        let (a, b) = (next_serve_request(), next_serve_request());
        assert!(b > a);
    }

    #[test]
    fn resolves_bundled_drafter_and_explicit_path() {
        let dir = Path::new("/tmp/qwen4-synth");
        if !dir.join("config.json").is_file() {
            return;
        }
        let opts = Qwen4CliOptions { use_spec: true, ..Qwen4CliOptions::new() };
        assert_eq!(resolve_drafter_dir(dir, &opts).unwrap(), Some(dir.join("Dflash2")));
        assert_eq!(resolve_drafter_dir(dir, &Qwen4CliOptions::new()).unwrap(), None);
    }

    #[test]
    fn long_context_requires_explicit_capacity_and_headroom() {
        let weights = MemoryGuard::qwen4_active_text_weights_bytes(true);
        let draft = MemoryGuard::qwen4_drafter_bytes(true);
        assert_eq!(Qwen4CliOptions::new().max_seq_len.unwrap_or(DEFAULT_QWEN4_CONTEXT), 262_144);
        for (gb, reserve) in [(64, 8), (128, 12)] {
            for n in [262_144, 524_288, 1_048_576] {
                let plan = plan_max_seq_len_from_budget(gb*GIB, reserve*GIB, weights, draft, 1, n, 1_048_576);
                if gb == 64 && n == 1_048_576 {
                    assert!(plan.is_err());
                } else {
                    assert_eq!(plan.unwrap(), n);
                }
            }
        }
        assert!(plan_max_seq_len_from_budget(128*GIB, 12*GIB, weights, draft, 1, 524_288, 262_144).is_err());
        assert!(plan_max_seq_len_from_budget(128*GIB, 12*GIB, weights, draft, 1, 1_048_577, 1_048_576).is_err());
    }

    #[test]
    fn dynamic_context_matches_memory_budget() {
        let weights = MemoryGuard::qwen4_active_text_weights_bytes(false);
        assert_eq!(
            plan_max_seq_len_from_budget(128 * GIB, 12 * GIB, weights, 0, 1, 262_144, 1_048_576).unwrap(),
            262_144
        );
        assert!(plan_max_seq_len_from_budget(64 * GIB, 8 * GIB, weights, 0, 1, 1_048_576, 1_048_576).is_err());
        assert!(plan_max_seq_len_from_budget(128 * GIB, 12 * GIB, weights, 0, 8, 1_048_576, 1_048_576).is_err());
    }

    #[test]
    fn vmm_startup_admission_relaxes_eager_kv_cap_but_keeps_fixed_state_limits() {
        let weights = MemoryGuard::qwen4_active_text_weights_bytes(false);
        let budget = MemoryGuard::qwen4_budget(64 * GIB, 8 * GIB, weights, 0, 1);
        let requested = 1_048_576;
        assert!(requested > budget.max_context_tokens);
        let hard_ceiling = 64 * GIB;
        let fixed = budget
            .weights_bytes
            .saturating_add(budget.drafter_bytes)
            .saturating_add(budget.fixed_state_bytes);
        assert!(fixed <= hard_ceiling);

        let eager = check_context_with_vmm(budget.clone(), requested, requested, false, hard_ceiling, fixed);
        assert!(eager.is_err(), "{eager:?}");
        assert!(eager.unwrap_err().contains("exceeds the Qwen4 memory budget"));

        let (cap, warning) =
            check_context_with_vmm(budget.clone(), requested, requested, true, hard_ceiling, fixed).unwrap();
        assert_eq!(cap, requested.min(MAX_QWEN4_CONTEXT));
        let warning = warning.expect("VMM admission above the eager cap must warn");
        assert!(warning.contains("CUDA VMM demand-paging"), "{warning}");
        assert!(warning.contains("VmmBudgetTracker"), "{warning}");

        let overflow = check_context_with_vmm(
            budget.clone(),
            requested,
            requested,
            true,
            hard_ceiling,
            hard_ceiling.saturating_add(1),
        );
        assert!(overflow.is_err(), "{overflow:?}");

        assert!(check_context_with_vmm(budget.clone(), 0, requested, true, hard_ceiling, fixed).is_err());
        assert!(check_context_with_vmm(budget, requested + 1, requested, true, hard_ceiling, fixed).is_err());
        assert_eq!(check_context(MemoryGuard::qwen4_budget(128 * GIB, 12 * GIB, weights, 0, 1), 262_144, 1_048_576).unwrap(), 262_144);
    }

    #[test]
    fn reasoning_effort_accepts_names_and_numbers() {
        assert_eq!(normalize_reasoning_effort("off").unwrap(), "off");
        assert_eq!(normalize_reasoning_effort("xhigh").unwrap(), "xhigh");
        assert_eq!(normalize_reasoning_effort("0.1").unwrap(), "low");
        assert_eq!(normalize_reasoning_effort("0.8").unwrap(), "xhigh");
        assert_eq!(normalize_reasoning_effort("0.9").unwrap(), "high");
        assert_eq!(normalize_reasoning_effort("0.99").unwrap(), "xhigh");
        assert_eq!(normalize_reasoning_effort("0.5").unwrap(), "high");
        assert!(normalize_reasoning_effort("maybe").is_err());
    }

    #[test]
    fn production_vocab_requires_valid_tokenizer() {
        let invalid = Path::new("/nonexistent-bare-qwen4-tokenizer");
        assert!(Qwen4Text::from_dir(invalid, 248_320).is_err());
    }

    #[test]
    fn validate_response_formats() {
        assert!(<Qwen4ServeBackend as InferenceBackend>::validate_response_format(&ResponseFormat::Text).is_ok());
        assert!(<Qwen4ServeBackend as InferenceBackend>::validate_response_format(&ResponseFormat::JsonObject).is_ok());
        assert!(<Qwen4ServeBackend as InferenceBackend>::validate_response_format(&ResponseFormat::JsonSchema(
            serde_json::json!({"type": "object"})
        )).is_ok());
    }

    fn load_or_skip_for_headroom<T>(result: Result<T, String>) -> Option<T> {
        match result {
            Ok(value) => Some(value),
            Err(error)
                if error.contains("insufficient unified memory headroom")
                    || error.contains("exceed Anti-Zombie hard ceiling") =>
            {
                eprintln!("skipping: {error}");
                None
            }
            Err(error) => panic!("{error}"),
        }
    }

    #[test]
    fn multilane_startup_errors_reach_the_caller() {
        let dir = std::env::temp_dir().join(format!("qwen4-lane-error-{}", std::process::id()));
        std::fs::create_dir(&dir).unwrap();
        let config = serde_json::json!({
            "model_type": "qwen4_moe",
            "text_config": {
                "model_type": "qwen4_moe_text", "hidden_size": 2048, "vocab_size": 8192,
                "num_hidden_layers": 1, "layer_types": ["full_attention"],
                "hc_count": 4, "hc_lowrank": 256, "num_experts": 8, "num_experts_per_tok": 2,
                "moe_intermediate_size": 512, "num_attention_heads": 16,
                "num_key_value_heads": 2, "head_dim": 256, "eos_token_id": 1,
                "max_position_embeddings": 8192
            },
            "quantization_config": {
                "quant_algo": "MIXED_PRECISION",
                "quantized_layers": {
                    "model.language_model.layers.0.mlp.experts": {"quant_algo": "NVFP4", "group_size": 16}
                }
            }
        });
        std::fs::write(dir.join("config.json"), config.to_string()).unwrap();
        std::fs::write(dir.join("tokenizer.json"), "{}").unwrap();
        let opts = Qwen4CliOptions {
            lanes: bare_model::qwen4_batch::MAX_QWEN4_LANES + 1,
            max_seq_len: Some(512),
            no_shortlist: true,
            use_spec: false,
            ..Qwen4CliOptions::new()
        };
        let result = Qwen4MultiLaneServeBackend::load_http_multilane(&dir, "test".into(), &opts, 0);
        std::fs::remove_dir_all(dir).unwrap();
        let error = result.err().expect("too many lanes must fail at startup");
        assert!(error.contains("paged lanes"), "{error}");
    }

    #[test]
    fn fast_cache_is_separate_and_bench_reports_only_qwen4_ops() {
        use bare_model::{exec_mode::FAST_OPS, ExecMode};
        let dir = Path::new("/tmp/qwen4-synth");
        let base = checkpoint_fingerprint(dir).unwrap();
        assert_eq!(base, cache_fingerprint(dir, ExecMode::Exact).unwrap());
        let fast = cache_fingerprint(dir, ExecMode::Fast).unwrap();
        assert_ne!(base, fast);
        // FAST caches from before W8A8 must not be restored.
        let mut before_w8a8 = base;
        for (byte, salt) in before_w8a8.iter_mut().zip(*b"q4-fast-hc-wy-v1") {
            *byte ^= salt;
        }
        assert_ne!(before_w8a8, fast);
        for (qwen4, mode, expected) in [
            (true, ExecMode::Fast, FAST_OPS),
            (true, ExecMode::Exact, &[][..]),
            (false, ExecMode::Fast, &[][..]),
        ] {
            let json = crate::execution_json(mode, false, qwen4);
            assert_eq!(json["reordered_ops"], serde_json::json!(expected));
        }
    }

    #[test]
    #[ignore = "requires CUDA and scripts/gen_qwen4_synth.py --aeon4 --out /tmp/aeon4-synth"]
    fn aeon4_bench_reports_native_precision() {
        let _gpu = GPU.lock().unwrap_or_else(|e| e.into_inner());
        let dir = PathBuf::from(
            std::env::var_os("BARE_AEON4_SYNTH").unwrap_or_else(|| "/tmp/aeon4-synth".into()),
        );
        let opts = Qwen4CliOptions {
            max_seq_len: Some(512),
            warmup: 1,
            iters: 1,
            ..Qwen4CliOptions::new()
        };
        let req = RunRequest {
            prompt: "What is 2 + 2?".into(),
            raw: true,
            max_tokens: 4,
        };
        let report = bench_qwen4(
            &dir,
            &opts,
            &req,
            crate::bench_cli::Presentation {
                json: true,
                no_color: true,
            },
        )
        .unwrap();
        let line = report
            .lines()
            .find_map(|s| s.strip_prefix("BARE_BENCH_JSON "))
            .unwrap();
        let json: Value = serde_json::from_str(line).unwrap();
        assert_eq!(json["completion_tokens"], 4);
        assert_eq!(json["fp8_dense"], false);
        assert_eq!(json["execution"]["dense"], "fp8+bf16");
        assert_eq!(json["execution"]["ple"], "bf16");
        assert_eq!(json["execution"]["lm_head"], "bf16");
        assert_eq!(json["execution"]["native_fp8_projections"], 48);
    }

    #[test]
    fn synth_bench_plain_and_spec_greedy_hashes_match() {
        let _gpu = GPU.lock().unwrap_or_else(|e| e.into_inner());
        let dir = Path::new("/tmp/qwen4-synth");
        if !dir.join("config.json").is_file()
            || bare_cuda::CudaDevice::count().unwrap_or(0) <= 0
        {
            return;
        }
        let req = RunRequest { prompt: String::from("The capital of France is"), raw: true, max_tokens: 12 };
        let opts = Qwen4CliOptions {
            use_spec: true,
            max_seq_len: Some(512),
            shortlist_len: 256,
            os_reserve_gb: Some(2),
            ..Qwen4CliOptions::new()
        };
        let text =
            Qwen4Text::from_dir(dir, Qwen4Config::from_dir(dir).unwrap().vocab_size).unwrap();
        let Some(mut rt) = load_or_skip_for_headroom(load_qwen4_engine(dir, &opts)) else {
            return;
        };
        let prompt = render_prompt(&text, &req.prompt, true, &opts).unwrap();
        let run = |rt: &mut Qwen4Runtime, output: &mut Vec<u32>| {
            rt.engine.reset_caches().unwrap();
            let mut no_events = |_event| {};
            let mut parser = Qwen4StreamParser::new(&[], "test", false);
            let _ = generate_with_text(
                rt, &prompt, req.max_tokens, None, "off", &SamplingParams::default(),
                &text, output, &mut no_events, &mut parser,
            ).unwrap();
        };
        let mut spec_output = Vec::new();
        run(&mut rt, &mut spec_output);
        rt.drafter = None;
        let mut plain_output = Vec::new();
        run(&mut rt, &mut plain_output);
        assert_eq!(
            hash_tokens(&spec_output), hash_tokens(&plain_output),
            "speculative greedy drifted from plain greedy"
        );
    }

    #[test]
    fn single_stream_stops_when_the_receiver_disconnects() {
        let _gpu = GPU.lock().unwrap_or_else(|e| e.into_inner());
        let dir = Path::new("/tmp/qwen4-synth");
        if !dir.join("config.json").is_file() || bare_cuda::CudaDevice::count().unwrap_or(0) <= 0 {
            return;
        }
        let opts = Qwen4CliOptions {
            max_seq_len: Some(512),
            os_reserve_gb: Some(2),
            ..Qwen4CliOptions::new()
        };
        let mut backend = Qwen4ServeBackend::load_for_http(dir, "test-model".into(), &opts).unwrap();
        let params = GenerateParams {
            prompt: "Continue the sequence:".into(),
            max_tokens: 8,
            ..Default::default()
        };
        let stats = backend
            .generate_stream(&params, &mut |event| !matches!(event, StreamEvent::OutputTokens(_)))
            .unwrap();
        assert_eq!(stats.completion_tokens, 1);
        assert_eq!(stats.finish_reason, "cancelled");
    }

    #[test]
    fn eos_tokens_are_stripped_from_decoded_stream() {
        let dir = Path::new("/home/decapostos/Qwen4-35B-A3B");
        let text = if dir.join("tiktoken.model").is_file() {
            Qwen4Text::from_dir(dir, 248_320).unwrap()
        } else {
            Qwen4Text::Byte { vocab: 248_320 }
        };
        let eos_ids = [248_046u32, 248_044u32];
        let mut ids = text.encode("What do you need?").unwrap();
        ids.push(248_046);
        let mut parser = Qwen4StreamParser::new(&[], "test", false);
        let mut rendered = String::new();
        let mut first = None;
        emit_ids(
            &text,
            &eos_ids,
            &mut parser,
            &mut Utf8Hold::default(),
            &mut |ev| {
                if let Qwen4StreamEvent::Content(s) = ev {
                    rendered.push_str(&s);
                }
            },
            &mut first,
            &ids,
        );
        for ev in parser.finish() {
            if let Qwen4StreamEvent::Content(s) = ev {
                rendered.push_str(&s);
            }
        }
        assert!(!rendered.contains("<|im_end|>"), "leaked EOS: {rendered:?}");
        assert!(!rendered.contains("t248046"), "leaked byte-fallback EOS: {rendered:?}");
    }

    #[test]
    fn multibyte_characters_stream_whole_one_token_at_a_time() {
        let dir = Path::new("/home/decapostos/Qwen4-35B-A3B");
        let text = if dir.join("tiktoken.model").is_file() {
            Qwen4Text::from_dir(dir, 248_320).unwrap()
        } else {
            Qwen4Text::Byte { vocab: 248_320 }
        };
        let source = "up to √n and 6k±1, déjà vu 🙂 日本語";
        let ids = text.encode(source).unwrap();
        let mut parser = Qwen4StreamParser::new(&[], "test", false);
        let mut hold = Utf8Hold::default();
        let mut rendered = String::new();
        let mut first = None;
        let mut push = |ev| {
            if let Qwen4StreamEvent::Content(s) = ev {
                rendered.push_str(&s);
            }
        };
        for id in &ids {
            emit_ids(&text, &[], &mut parser, &mut hold, &mut push, &mut first, &[*id]);
        }
        flush_hold(&mut hold, &text, &mut parser, &mut push);
        for ev in parser.finish() {
            push(ev);
        }
        assert!(!rendered.contains('\u{fffd}'), "split character: {rendered:?}");
        assert_eq!(rendered, text.decode(&ids).unwrap());
    }

    #[test]
    fn utf8_hold_releases_a_real_replacement_character() {
        let text = Qwen4Text::Byte { vocab: 248_320 };
        let mut hold = Utf8Hold::default();
        // Byte fallback never ends in U+FFFD, so nothing is held.
        assert_eq!(hold.push(&text, &[1, 2]).as_deref(), Some("t1 t2 "));
        assert!(hold.flush(&text).is_none());
    }

    fn test_cfg(names: &[&str], default: Option<&str>, merge: bool) -> LoraCliConfig {
        LoraCliConfig {
            specs: names
                .iter()
                .map(|name| LoraAdapterSpec {
                    name: (*name).to_owned(),
                    dir: PathBuf::from(format!("/tmp/{name}")),
                    scale: 1.0,
                })
                .collect(),
            infos: names
                .iter()
                .map(|name| LoraAdapterInfo {
                    name: (*name).to_owned(),
                    dir: PathBuf::from(format!("/tmp/{name}")),
                    base_model: None,
                    rank: 4,
                    alpha: 8.0,
                    use_rslora: false,
                    user_scale: 1.0,
                    num_modules: 1,
                    gpu_bytes: 32,
                    fingerprint: [1u8; 16],
                })
                .collect(),
            default_name: default.map(str::to_owned),
            scale: 1.0,
            merge,
        }
    }

    #[test]
    fn lora_name_parsing_rejects_reserved_and_invalid_names() {
        assert_eq!(parse_lora_name("code=/tmp/x").unwrap(), ("code".into(), "/tmp/x".into()));
        assert_eq!(parse_lora_name("/tmp/my-adapter").unwrap().0, "my-adapter");
        assert_eq!(parse_lora_name("org/repo").unwrap().0, "repo");
        assert!(parse_lora_name("base=/tmp/x").is_err());
        assert!(parse_lora_name("bad name=/tmp/x").is_err());
        assert!(parse_lora_name("=/tmp/x").is_err());
    }

    #[test]
    fn lora_config_validation() {
        let flags = LoraFlags {
            specs: vec![String::from("a=/tmp/a"), String::from("a=/tmp/b")],
            ..LoraFlags::default()
        };
        assert!(LoraCliConfig::build(&flags, true).is_err(), "duplicate names");
        let flags = LoraFlags {
            specs: vec![String::from("base=/tmp/a")],
            ..LoraFlags::default()
        };
        assert!(LoraCliConfig::build(&flags, true).is_err(), "reserved name");
        let flags = LoraFlags {
            specs: vec![String::from("a=/tmp/a")],
            default: Some(String::from("missing")),
            ..LoraFlags::default()
        };
        assert!(LoraCliConfig::build(&flags, true).is_err(), "unknown default");
        let flags = LoraFlags {
            specs: vec![String::from("a=/tmp/a"), String::from("b=/tmp/b")],
            merge: true,
            ..LoraFlags::default()
        };
        assert!(LoraCliConfig::build(&flags, true).is_err(), "merge with two adapters");
        let flags = LoraFlags {
            specs: vec![String::from("a=/tmp/a")],
            default: Some(String::from("a")),
            merge: true,
            scale: Some(f32::NAN),
        };
        assert!(LoraCliConfig::build(&flags, true).is_err(), "non-finite scale");
    }

    #[test]
    fn resolve_lora_request_covers_base_default_and_not_found() {
        let cfg = test_cfg(&["a", "b"], Some("a"), false);
        assert_eq!(resolve_lora_request("m", None, &cfg).unwrap(), (Some("a".into()), "a".into()));
        assert_eq!(resolve_lora_request("m", Some("m"), &cfg).unwrap(), (Some("a".into()), "m".into()));
        assert_eq!(resolve_lora_request("m", Some("m:a"), &cfg).unwrap(), (Some("a".into()), "m:a".into()));
        assert_eq!(resolve_lora_request("m", Some("b"), &cfg).unwrap(), (Some("b".into()), "b".into()));
        assert_eq!(resolve_lora_request("m", Some("base"), &cfg).unwrap(), (None, "m".into()));
        assert_eq!(resolve_lora_request("m", Some("m:base"), &cfg).unwrap(), (None, "m".into()));
        let err = resolve_lora_request("m", Some("nonexistent"), &cfg).unwrap_err();
        assert!(err.starts_with(MODEL_NOT_FOUND_PREFIX), "{err}");

        let plain = test_cfg(&[], None, false);
        assert_eq!(resolve_lora_request("m", None, &plain).unwrap(), (None, "m".into()));
        assert_eq!(resolve_lora_request("m", Some("other"), &plain).unwrap(), (None, "other".into()));

        let merged = test_cfg(&["a"], Some("a"), true);
        assert!(resolve_lora_request("m", Some("base"), &merged).is_err());
    }

    #[test]
    fn multilane_backend_builds_heterogeneous_requests() {
        assert!(Qwen4MultiLaneServeBackend::heterogeneous());
        let cfg = test_cfg(&["a", "b"], None, false);
        assert_eq!(
            resolve_lora_request("base", Some("a"), &cfg).unwrap(),
            (Some("a".into()), "a".into())
        );
        assert_eq!(
            resolve_lora_request("base", Some("base"), &cfg).unwrap(),
            (None, "base".into())
        );
        let params = GenerateParams {
            prompt: "hello".into(),
            ..GenerateParams::default()
        };
        let messages = qwen4_messages_json(&params, None);
        assert!(messages.contains("hello"), "{messages}");
        assert!(qwen4_schema(&ResponseFormat::JsonObject).unwrap().is_some());
        assert!(qwen4_schema(&ResponseFormat::Text).unwrap().is_none());
    }

    #[test]
    fn listed_models_include_base_and_adapters() {
        let cfg = test_cfg(&["a", "b"], Some("a"), false);
        let models = listed_lora_models("m", &cfg);
        assert_eq!(models.len(), 3);
        assert_eq!(models[0].id, "m");
        assert!(models[0].root.is_none());
        assert_eq!(models[1].id, "a");
        assert_eq!(models[1].parent.as_deref(), Some("m"));
        assert_eq!(adapter_hex(&bare_model::BASE_ADAPTER_FP), "00000000000000000000000000000000");
    }

    #[test]
    fn qwen4_l1_cache_bytes_parses_env_override_and_defaults() {
        const MIB: usize = 1024 * 1024;
        const GIB: usize = 1024 * MIB;
        assert_eq!(parse_qwen4_l1_cache_bytes(None, 4 * GIB), 4 * GIB);
        assert_eq!(parse_qwen4_l1_cache_bytes(Some("8"), 4 * GIB), 8 * GIB);
        assert_eq!(parse_qwen4_l1_cache_bytes(Some("0.5"), 4 * GIB), 512 * MIB);
        assert_eq!(parse_qwen4_l1_cache_bytes(Some("0.01"), 4 * GIB), 64 * MIB);
        assert_eq!(parse_qwen4_l1_cache_bytes(Some("0"), 4 * GIB), 4 * GIB);
        assert_eq!(parse_qwen4_l1_cache_bytes(Some("-1"), 4 * GIB), 4 * GIB);
        assert_eq!(parse_qwen4_l1_cache_bytes(Some("abc"), 4 * GIB), 4 * GIB);
    }

    #[test]
    fn visible_stops_span_deltas_ignore_reasoning_and_flush_on_eos() {
        for (tail, expected, matched) in [("Pafter", "ok", Some("STOP")), ("", "okSTO", None)] {
            let mut output = String::new();
            let mut thought = String::new();
            let mut send = |ev| {
                match ev {
                    StreamEvent::Content(t) => output.push_str(&t),
                    StreamEvent::Reasoning(t) => thought.push_str(&t),
                    _ => {}
                }
                true
            };
            let mut stops = VisibleStops::default();
            let delimiters = ["STOP".to_string()];
            assert!(stops.emit(StreamEvent::Content("okST".into()), &delimiters, &mut send));
            assert!(stops.emit(StreamEvent::Reasoning("STOP".into()), &delimiters, &mut send));
            assert_eq!(
                stops.emit(StreamEvent::Content(format!("O{tail}")), &delimiters, &mut send),
                matched.is_none()
            );
            let mut stats = GenerateStats {
                finish_reason: if matched.is_some() { "cancelled" } else { "length" }.into(),
                ..Default::default()
            };
            stops.finish(&mut stats, &mut send);
            assert_eq!(stats.stop_sequence.as_deref(), matched);
            assert_eq!(output, expected);
            assert_eq!(thought, "STOP");
        }
    }

    #[test]
    fn ordered_count_request_preserves_tools_effort_and_selection() {
        let mut params = GenerateParams {
            is_chat: true,
            reasoning_effort: 0.8,
            tool_choice: Some(serde_json::json!("required")),
            ..Default::default()
        };
        assert!(validate_qwen4_choice(&params)
            .unwrap_err()
            .contains("needs tools"));
        params.tools = Some(vec![
            serde_json::json!({"type":"function","function":{"name":"lookup"}}),
        ]);
        let wire = WireChat {
            messages_json: "[]".into(),
            tools_json: Some(r#"[{"type":"function","function":{"name":"lookup"}}]"#.into()),
        };
        let chat = ChatRequest::new(&params, Some(&wire));
        let req = chat.request(&params);
        assert_eq!(req.tools_json, wire.tools_json.as_deref());
        assert_eq!(req.effort, "xhigh");
        assert_eq!(req.tool_choice, params.tool_choice.as_ref());
        assert!(validate_qwen4_choice(&params).is_ok());
        params.tool_choice = Some(serde_json::json!({"function":{"name":"absent"}}));
        assert!(validate_qwen4_choice(&params).unwrap_err().contains("undeclared"));
        params.tool_choice = Some(serde_json::json!({"function":{"name":"lookup"}}));
        assert!(validate_qwen4_choice(&params).is_ok());
        params.response_format = ResponseFormat::JsonObject;
        assert!(validate_qwen4_choice(&params)
            .unwrap_err()
            .contains("cannot enforce"));
    }

    #[test]
    fn structured_vocabulary_retries_failure_and_reuses_success() {
        let mut slot = None;
        assert!(load_once(&mut slot, || Err("unavailable".into())).is_err());
        assert_eq!(*load_once(&mut slot, || Ok(42)).unwrap(), 42);
        assert_eq!(*load_once(&mut slot, || panic!("reloaded")).unwrap(), 42);
    }

    #[test]
    fn single_ram_budget_scales_and_respects_reserve_and_override() {
        let meta = Qwen4CacheMetadata {
            checkpoint_fingerprint: [0; 16],
            fp8_dense: false,
            w4a4_experts: true,
            tap_layer_ids: vec![],
            tap_mode: 0,
        };
        let guard = MemoryGuard::new(MemoryGuardConfig {
            max_mem_bytes: None,
            os_reserve_bytes: Some(12 * GIB),
        });
        let mut host = HostMemInfo {
            mem_total_bytes: 128 * GIB,
            mem_available_bytes: 32 * GIB,
            swap_total_bytes: 0,
            swap_free_bytes: 0,
        };
        let cap = |host: &HostMemInfo, value: Option<&str>| {
            single_cache(&guard, host, meta.clone(), value)
                .unwrap()
                .capacity_bytes() as u64
        };
        assert_eq!(cap(&host, None), 20 * GIB);
        assert_eq!(cap(&host, Some("2")), 2 * GIB);
        host.mem_available_bytes = 13 * GIB;
        assert_eq!(cap(&host, Some("8")), GIB);
    }
}
