//! Single-sequence text entry points for the dense hybrid checkpoint.
use std::{
    borrow::Cow,
    path::{Path, PathBuf},
    sync::{atomic::AtomicUsize, Arc},
    time::Instant,
};

use crate::muse_glimmer_cli::v2::{self, V2Cache};
use crate::xray_tap::Tracer;
use bare_cuda::{CudaContext, CudaDevice};
use bare_model::{
    generate_stream,
    model_engine::generate_prefilled_stream,
    prefix_cache::ssd_cache::{
        checksum,
        format::{quant_flags, BareCompatSpec, ExecModeWire, GuaranteeTier, SamplerWire},
        page_state::PageMetaTable,
        sampler_bridge::runtime_build_sha256,
        v2_store::{V2PrefixHit, V2RestoreReport},
        SsdCacheConfig,
    },
    qwen35::{
        is_generation_eos,
        v2_adapter::{
            invalidate_page_meta_from_pos, qwen35_engine_spec, HybridPageSource, Qwen35CompatIdentity,
            Qwen35HybridAdapter, QWEN35_V2_PAGE_TOKENS,
        },
        Qwen35Archive, Qwen35Binding, Qwen35Config, Qwen35Engine, MTP_FILE, PREFILL_CHUNK,
    },
    tokenizer::{ByteLevelDecoder, Qwen35ChatTemplate},
    xray::Tap,
    BareModelEngine, BareTokenizer, GenOutput, Qwen4StreamEvent, Qwen4StreamParser, SamplingParams,
};
use bare_runtime::mem_guard::{MemoryGuard, MemoryGuardConfig};
use bare_server::checkpoints::{
    CheckpointError, CheckpointSelectorDto, CheckpointSummaryDto, RestoreCheckpointRequest,
    RestoreCheckpointResponse, SaveCheckpointRequest, SaveCheckpointResponse, VerifyCheckpointResponse,
};
use bare_server::{
    serve_http_with_config, GenerateParams, GenerateStats, InferenceBackend, RequestValidator,
    ServeConfig, SoloSpecStats, StreamEvent,
};
use serde_json::{json, Value};

const DEFAULT_CONTEXT: usize = 32768;

pub(super) fn solospec_label(stats: SoloSpecStats) -> String {
    if stats.sampled {
        "SoloSpec · target only (sampled)".into()
    } else if stats.proposed == 0 {
        "SoloSpec · no proposals".into()
    } else {
        let unit = if stats.trees == 1 { "tree" } else { "trees" };
        format!(
            "SoloSpec · {}/{} nodes · {} {unit}",
            stats.accepted, stats.proposed, stats.trees
        )
    }
}

fn solospec_stats(engine: &Qwen35Engine, sampling: &SamplingParams) -> Option<SoloSpecStats> {
    let trees = engine.solospec_trees()?;
    let (proposed, accepted) = engine.solospec_counts();
    Some(SoloSpecStats {
        proposed,
        accepted,
        trees,
        sampled: !sampling.is_greedy(),
    })
}

/// Record explicit flags during parsing (a prompt or path may itself look like a flag).
#[derive(Default)]
pub(super) struct TargetOnlyFlags {
    unsupported: Option<String>,
    /// The first `--ssd-cache-*` flag. Only serving and chat keep a cache.
    ssd: Option<String>,
    system: bool,
    draft_steps: bool,
}

impl TargetOnlyFlags {
    pub fn observe(&mut self, flag: &str) {
        self.system |= flag == "--system";
        self.draft_steps |= flag == "--draft-steps";
        if matches!(
            flag,
            "--image"
                | "--fp8-dense"
                | "--exact-prefill"
                | "--prefill-chunk"
                | "--shortlist-len"
                | "--no-shortlist"
                | "--lora"
                | "--default-lora"
                | "--lora-scale"
                | "--lora-merge"
                | "--json-schema"
                | "--verify-baseline"
        ) {
            self.unsupported.get_or_insert_with(|| flag.to_owned());
        }
        if matches!(flag, "--ssd-cache-dir" | "--ssd-cache-gb") {
            self.ssd.get_or_insert_with(|| flag.to_owned());
        }
    }

    /// For `bare run` and `bare bench`.
    pub fn check(&self) -> Result<(), String> {
        self.check_serving()?;
        self.ssd.as_deref().map_or(Ok(()), Self::reject)
    }

    /// For `bare serve` and `bare chat`, which have an SSD cache.
    pub fn check_serving(&self) -> Result<(), String> {
        self.unsupported
            .as_deref()
            .or(self.draft_steps.then_some("--draft-steps"))
            .or(self.system.then_some("--system"))
            .map_or(Ok(()), Self::reject)
    }

    fn reject(flag: &str) -> Result<(), String> {
        Err(format!("qwen3_5 target-only text inference does not support {flag}"))
    }

    pub fn check_muse(&self, use_spec: bool) -> Result<(), String> {
        if self.draft_steps && !use_spec {
            return Err("Muse Glimmer --draft-steps requires --drafter <assistant_dir>".into());
        }
        if let Some(flag) = self.unsupported.as_ref().or(self.ssd.as_ref()) {
            return Err(format!("Muse Glimmer text inference does not support {flag}"));
        }
        Ok(())
    }
}

pub(super) fn inspect(
    dir: &Path,
    context: Option<usize>,
    mem: MemoryGuardConfig,
    mtp: usize,
) -> Result<(), String> {
    let cfg = Qwen35Config::from_file(dir.join("config.json"))?;
    let archive = Qwen35Archive::open_dir(dir)?;
    let binding = Qwen35Binding::bind(&cfg, &archive)?;
    let context = context.unwrap_or(DEFAULT_CONTEXT);
    let chunk = PREFILL_CHUNK.min(context);
    let mut estimate = binding.estimate(context, chunk)?;
    if mtp != 0 {
        let head = bare_model::qwen35::MtpBinding::open(dir)?;
        println!(
            "Native MTP depth {mtp}: {} extra bytes",
            head.include_depth(&mut estimate, context, chunk, mtp)?
        );
    }
    let budget = estimate.guarded_budget(&MemoryGuard::new(mem))?;
    let decode_cache = if mtp == 0 { binding.decode_cache_bytes(&estimate, &budget) } else { 0 };
    let tokenizer = BareTokenizer::from_dir(dir)?;
    Qwen35ChatTemplate::load(dir)?;
    println!("Architecture: qwen3_5 (text)\nModel dir: {}", dir.display());
    println!(
        "Context: {context} | prefill chunk: {chunk} | vocabulary: {}",
        tokenizer.vocab_size()
    );
    println!(
        "Planned bytes (one sequence, {} text tensors):",
        binding.tensors().len()
    );
    for (label, bytes) in [
        ("Text weight payload", estimate.weights_bytes),
        ("Full-attention FP8 KV", estimate.kv_bytes),
        ("Recurrent matrices", estimate.recurrent_bytes),
        ("Convolution history", estimate.conv_history_bytes),
        ("Prefill scratch", estimate.scratch_bytes),
        ("Device logits", estimate.logits_bytes),
        ("Host logits", estimate.host_logits_bytes),
        ("Alignment", estimate.alignment_bytes),
        ("Decode weight cache", decode_cache),
        ("Total", estimate.total_bytes + decode_cache),
    ] {
        println!("  {label}: {bytes}");
    }
    if let Some(bytes) = estimate.decode_scale_bytes(&budget).filter(|_| mtp == 0 && decode_cache == 0) {
        println!("  Optional target decode scales (reclaimable): +{bytes}");
    }
    println!(
        "MemoryGuard: {} | available after reserve: {} bytes",
        budget.profile, budget.hard_ceiling_bytes
    );
    Ok(())
}

pub(super) struct Prompt<'a> {
    pub text: &'a str,
    /// None for raw text; zero for chat with disabled thinking.
    pub effort: Option<f32>,
}

impl Prompt<'_> {
    fn validate(&self) -> Result<(), String> {
        if let Some(effort) = self.effort {
            Qwen35ChatTemplate::validate_effort(effort)?;
        }
        Ok(())
    }

    fn encode(&self, backend: &Backend) -> Result<Vec<u32>, String> {
        if let Some(effort) = self.effort {
            let messages = [json!({"role":"user","content":self.text})];
            backend.encode_chat(&messages, effort)
        } else {
            backend.tokenizer.encode(self.text, false)
        }
    }
}

#[derive(Debug)]
pub(super) enum Accelerator {
    Target,
    Mtp(usize),
    Dflash2(std::path::PathBuf),
    SoloSpec(std::path::PathBuf),
}

/// Fingerprint of files that replacing or modifying changes, without reading them.
pub(super) fn stamp_files(label: &str, files: &[PathBuf]) -> Result<[u8; 16], String> {
    use std::os::unix::fs::MetadataExt;
    let mut stamps = label.to_owned();
    for path in files {
        let meta = path.metadata().map_err(|e| format!("{}: {e}", path.display()))?;
        let stamp = [meta.dev(), meta.ino(), meta.len(), meta.mtime() as u64, meta.mtime_nsec() as u64];
        stamps.push_str(&format!(" {stamp:?}"));
    }
    let mut out = [0; 16];
    out[..8].copy_from_slice(&checksum(stamps.as_bytes()).to_le_bytes());
    out[8..].copy_from_slice(&checksum(format!("bssd-v2 {stamps}").as_bytes()).to_le_bytes());
    Ok(out)
}

/// What a checkpoint must share with this process to be restored.
fn compat_identity(dir: &Path, accelerator: &Accelerator) -> Result<Qwen35CompatIdentity, String> {
    let mut model_fingerprint = bare_model::checkpoint_fingerprint(dir)?;
    if !dir.join("model.safetensors.index.json").is_file() {
        // The fingerprint then covers no weights.
        let entries = std::fs::read_dir(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
        let mut files: Vec<_> = entries
            .filter_map(|entry| Some(entry.ok()?.path()))
            .filter(|p| p.extension().is_some_and(|e| e == "safetensors") && !p.ends_with(MTP_FILE))
            .collect();
        files.sort();
        model_fingerprint = stamp_files(&format!("target {model_fingerprint:?}"), &files)?;
    }
    // SoloSpec keeps no state besides the tokens.
    let drafter_fp = match accelerator {
        Accelerator::Target | Accelerator::SoloSpec(_) => [0; 16],
        // The state does not depend on the draft depth.
        Accelerator::Mtp(_) => stamp_files("mtp", &[dir.join(MTP_FILE)])?,
        Accelerator::Dflash2(path) => {
            stamp_files("dflash2", &["config.json", "model.safetensors"].map(|f| path.join(f)))?
        }
    };
    Ok(Qwen35CompatIdentity {
        exec_mode: ExecModeWire::Exact,
        quant_flags: if drafter_fp == [0; 16] { 0 } else { quant_flags::HAS_DRAFTER },
        sm_arch_code: v2::SM_ARCH_CODE,
        model_fingerprint,
        adapter_fp: [0; 16],
        drafter_fp,
        runtime_build_sha256: runtime_build_sha256(),
    })
}

/// The `.bssd` v2 store behind a [`Backend`], and which pages of its engine are in there.
///
/// Sampled turns do not maintain the state of a drafter, so they are stored under a spec of
/// their own. Only greedy turns of an engine with such a drafter depend on that state.
struct Ssd {
    cache: V2Cache<Qwen35CompatIdentity>,
    target: BareCompatSpec,
    /// `None` without a drafter that keeps state.
    drafted: Option<BareCompatSpec>,
    table: PageMetaTable,
    /// The spec of the copies in `table`. Checkpoints cannot refer to pages of another one.
    copies: Option<BareCompatSpec>,
}

impl Ssd {
    fn open(
        cfg: &SsdCacheConfig,
        identity: Qwen35CompatIdentity,
        target: BareCompatSpec,
        drafted: Option<BareCompatSpec>,
        capacity: usize,
    ) -> Result<Option<Self>, String> {
        let cache = V2Cache::open_unless_locked(cfg, identity, target.clone(), 1)?;
        Ok(cache.map(|cache| Self {
            cache,
            target,
            drafted,
            table: PageMetaTable::new(capacity.div_ceil(QWEN35_V2_PAGE_TOKENS)),
            copies: None,
        }))
    }

    fn for_engine(
        cfg: &SsdCacheConfig,
        dir: &Path,
        accelerator: &Accelerator,
        engine: &Qwen35Engine,
    ) -> Result<Option<Self>, String> {
        let identity = compat_identity(dir, accelerator)?;
        let target = qwen35_engine_spec(engine, &identity, false)?.ok_or("no qwen3_5 target state")?;
        let drafted = match identity.quant_flags & quant_flags::HAS_DRAFTER {
            0 => None,
            _ => qwen35_engine_spec(engine, &identity, true)?,
        };
        Self::open(cfg, identity, target, drafted, engine.max_seq_len())
    }

    /// The page table for state of `spec`. The one left behind has no copies, so it stays right
    /// if this one never comes back.
    fn take_table(&mut self, spec: BareCompatSpec) -> PageMetaTable {
        if self.copies.as_ref() != Some(&spec) {
            self.table.reset_all();
            self.copies = Some(spec);
        }
        let table = self.table.clone();
        self.table.reset_all();
        table
    }

    /// Lend the live conversation to `f`.
    fn with_live<R>(
        &mut self,
        engine: &mut Qwen35Engine,
        f: impl FnOnce(&mut V2Cache<Qwen35CompatIdentity>, &mut Qwen35HybridAdapter) -> R,
    ) -> Result<R, String> {
        let source = Qwen35HybridAdapter::new(engine, &self.cache.identity)?;
        let table = self.take_table(source.compat_spec());
        let mut source = source.with_page_meta(table)?;
        let result = f(&mut self.cache, &mut source);
        self.table = source.into_page_meta();
        Ok(result)
    }

    /// Lend the engine to `f`, which may restore state of the target alone or, if `drafted`, of
    /// the drafter as well.
    fn with_target<R>(
        &mut self,
        engine: &mut Qwen35Engine,
        drafted: bool,
        f: impl FnOnce(&V2Cache<Qwen35CompatIdentity>, &mut Qwen35HybridAdapter) -> R,
    ) -> Result<R, String> {
        let target = Qwen35HybridAdapter::for_restore(engine, &self.cache.identity, drafted)?;
        // Not the spec that is being restored: `f` may leave the conversation as it is.
        let held = self.copies.clone();
        let table = self.table.clone();
        self.table.reset_all();
        let mut target = target.with_page_meta(table)?;
        let result = f(&self.cache, &mut target);
        let restored = !target.committed_tokens().is_empty();
        self.copies = if restored { Some(target.compat_spec()) } else { held };
        self.table = target.into_page_meta();
        Ok(result)
    }

    /// The stored conversation that saves more than `known` tokens of `prompt`, and whether it
    /// has the state of the drafter.
    fn lookup(&mut self, prompt: &[u32], known: usize, greedy: bool) -> Option<(V2PrefixHit, bool)> {
        let Self { cache, target, drafted, .. } = self;
        let with_draft = drafted.as_ref().and_then(|spec| cache.lookup_as(spec, prompt, known));
        let known = with_draft.as_ref().map_or(known, |hit| hit.matched_tokens);
        // A greedy turn would start over without the state of its drafter.
        let alone = if greedy && drafted.is_some() { None } else { cache.lookup_as(target, prompt, known) };
        alone.map(|hit| (hit, false)).or(with_draft.map(|hit| (hit, true)))
    }

    /// Replace the conversation in `engine` with `hit`. On failure the engine holds either what
    /// it did or nothing.
    fn restore_hit(&mut self, engine: &mut Qwen35Engine, (hit, drafted): &(V2PrefixHit, bool)) -> Result<(), String> {
        self.with_target(engine, *drafted, |cache, target| cache.restore_hit_into(target, hit))?
            .map(|_| ())
            .map_err(|e| e.to_string())
    }

    fn restore(
        &mut self,
        engine: &mut Qwen35Engine,
        req: &RestoreCheckpointRequest,
    ) -> Result<(V2RestoreReport, Option<SamplerWire>), CheckpointError> {
        restore_attempts(self.drafted.is_some(), req, |drafted, req| {
            self.with_target(engine, drafted, |cache, target| {
                cache.restore_into(target, req).map(|report| (report, target.export_sampler()))
            })
            .map_err(CheckpointError::Io)?
        })
    }
}

/// Try a checkpoint with the state of the drafter first, if there is one, then without. Falls
/// back to the context only if neither fits.
fn restore_attempts<R>(
    has_draft: bool,
    req: &RestoreCheckpointRequest,
    mut restore: impl FnMut(bool, &RestoreCheckpointRequest) -> Result<R, CheckpointError>,
) -> Result<R, CheckpointError> {
    if has_draft {
        let exact = RestoreCheckpointRequest { allow_context_fallback: false, ..req.clone() };
        match restore(true, &exact) {
            Err(CheckpointError::Incompatible(_)) => {}
            result => return result,
        }
    }
    restore(false, req)
}

/// Whether the tokens of a checkpoint can run as a prompt.
fn check_reprefill(tokens: &[u32], capacity: usize, vocab: usize) -> Result<(), CheckpointError> {
    let reason = if tokens.is_empty() || tokens.len() > capacity {
        format!("{} tokens do not fit in a context of {capacity}", tokens.len())
    } else if let Some(id) = tokens.iter().find(|&&id| id as usize >= vocab) {
        format!("token {id} is not in the vocabulary of {vocab}")
    } else {
        return Ok(());
    };
    Err(CheckpointError::Incompatible(format!("cannot run the saved tokens again: {reason}")))
}

struct Backend {
    engine: Qwen35Engine,
    tokenizer: Arc<BareTokenizer>,
    template: Arc<Qwen35ChatTemplate>,
    think_start: u32,
    think_end: u32,
    model_id: String,
    tap: Tap,
    ssd: Option<Ssd>,
    /// The last turn is not on SSD yet.
    unsaved: bool,
    /// Continues the conversation in `engine`, unless something else ran since.
    sampler: Option<SamplerWire>,
}

impl Backend {
    #[cfg(test)]
    fn load(
        dir: &Path,
        context: Option<usize>,
        mem: MemoryGuardConfig,
        accelerator: &Accelerator,
    ) -> Result<Self, String> {
        Self::load_with_slots(dir, context, mem, accelerator, None, None)
    }

    fn load_with_slots(
        dir: &Path,
        context: Option<usize>,
        mem: MemoryGuardConfig,
        accelerator: &Accelerator,
        prefix_slots: Option<usize>,
        ssd: Option<SsdCacheConfig>,
    ) -> Result<Self, String> {
        let start = Instant::now();
        let tokenizer = BareTokenizer::from_dir(dir)?;
        tokenizer.byte_level_decoder()?;
        let template = Qwen35ChatTemplate::load(dir)?;
        let marker = |text| match tokenizer.encode(text, false)?.as_slice() {
            &[id] => Ok(id),
            _ => Err(format!("qwen3_5 tokenizer needs a single token for {text}")),
        };
        let think_start = marker("<think>")?;
        let think_end = marker("</think>")?;
        let dev = CudaDevice::get(0).map_err(|e| e.to_string())?;
        let ctx = CudaContext::primary(&dev).map_err(|e| e.to_string())?;
        let guard = MemoryGuard::new(mem);
        let cap = context.unwrap_or(DEFAULT_CONTEXT);
        let mut engine = match accelerator {
            Accelerator::SoloSpec(path) => {
                Qwen35Engine::load_with_solospec(dir, ctx, &guard, cap, path)?
            }
            Accelerator::Dflash2(path) => {
                Qwen35Engine::load_with_dflash2(dir, ctx, &guard, cap, path)?
            }
            Accelerator::Mtp(mtp) => {
                Qwen35Engine::load_with_mtp_depth(dir, ctx, &guard, cap, *mtp)?
            }
            Accelerator::Target => Qwen35Engine::load(dir, ctx, &guard, cap)?,
        };
        engine.configure_prefix_cache(prefix_slots)?;
        let load = format!(
            "Cold load: {:.1} ms (qwen3_5, context={}, chunk={}, prefix_slots={}{})",
            start.elapsed().as_secs_f64() * 1000.,
            engine.max_seq_len(),
            PREFILL_CHUNK.min(engine.max_seq_len()),
            engine.prefix_slots(),
            if engine.solospec_trees().is_some() {
                ", SoloSpec loaded"
            } else {
                ""
            },
        );
        bare_model::startup::diagnostic(|| load.clone(), |_| load.clone());
        let ssd = match ssd {
            Some(cfg) if engine.prefix_slots() > 0 => Ssd::for_engine(&cfg, dir, accelerator, &engine)?,
            Some(_) => {
                eprintln!("[qwen35-prefix-cache] no prefix slots; running without SSD cache and checkpoints");
                None
            }
            None => None,
        };
        Ok(Self {
            engine,
            tokenizer: Arc::new(tokenizer),
            template: Arc::new(template),
            think_start,
            think_end,
            model_id: dir.display().to_string(),
            tap: Tap::default(),
            ssd,
            unsaved: false,
            sampler: None,
        })
    }

    fn encode_chat(&self, messages: &[serde_json::Value], effort: f32) -> Result<Vec<u32>, String> {
        self.tokenizer
            .encode(&self.template.render(messages, effort)?, false)
    }
}

/// The same set of functions must be visible to the template and the parser.
fn selected_tools(params: &GenerateParams) -> Result<(&[Value], bool), String> {
    let tools = params.tools.as_deref().unwrap_or_default();
    Qwen35ChatTemplate::validate_tools(tools)?;
    let Some(choice) = &params.tool_choice else {
        return Ok((tools, false));
    };
    match choice.as_str() {
        Some("none") => Ok((&[], false)),
        Some("auto") => Ok((tools, false)),
        Some("required") if !tools.is_empty() => Ok((tools, true)),
        Some("required") => Err("required tool_choice needs tools".into()),
        None if choice["type"] == "function" => {
            let name = choice["function"]["name"]
                .as_str()
                .ok_or("missing chosen tool name")?;
            let tool = tools
                .iter()
                .find(|t| t["function"]["name"] == name)
                .ok_or("tool_choice names an undeclared tool")?;
            Ok((std::slice::from_ref(tool), true))
        }
        _ => Err("unsupported tool_choice".into()),
    }
}

fn request_ids<'a>(
    params: &'a GenerateParams,
    tokenizer: &BareTokenizer,
    template: &Qwen35ChatTemplate,
) -> Result<Cow<'a, [u32]>, String> {
    if let Some(ids) = &params.prompt_ids {
        return Ok(Cow::Borrowed(ids));
    }
    let text = if params.is_chat {
        let (tools, required) = selected_tools(params)?;
        let mut messages = Cow::Borrowed(params.messages.as_slice());
        if required {
            messages.to_mut().insert(
                0,
                json!({"role":"system",
                "content":"You must call one of the provided functions in your next response."}),
            );
        }
        Cow::Owned(template.render_with_tools(&messages, params.reasoning_effort, tools)?)
    } else {
        Cow::Borrowed(params.prompt.as_str())
    };
    Ok(Cow::Owned(tokenizer.encode(&text, false)?))
}

/// Keep only a suffix that could still become a stop string. Never send a partial
/// delimiter to an SSE client, even when it spans tokens or ends inside a token.
#[derive(Default)]
pub(super) struct StopText(pub(super) String);

impl StopText {
    pub(super) fn push<'a>(&mut self, delta: String, stops: &'a [String]) -> (String, Option<&'a str>) {
        if stops.is_empty() {
            return (delta, None);
        }
        self.0.push_str(&delta);
        if let Some((cut, delimiter)) = stops
            .iter()
            .filter(|s| !s.is_empty())
            .filter_map(|s| self.0.find(s).map(|pos| (pos, s.as_str())))
            .min_by_key(|(pos, _)| *pos)
        {
            self.0.truncate(cut);
            return (std::mem::take(&mut self.0), Some(delimiter));
        }
        let max = stops.iter().map(String::len).max().unwrap_or(0);
        let cut = self
            .0
            .char_indices()
            .filter(|(i, _)| self.0.len() - i < max)
            .find(|(i, _)| stops.iter().any(|s| s.starts_with(&self.0[*i..])))
            .map_or(self.0.len(), |(i, _)| i);
        (self.0.drain(..cut).collect(), None)
    }
}

struct Output<'a> {
    chat: bool,
    tools: &'a [Value],
    thinking: bool,
    sampling: &'a SamplingParams,
    max_tokens: usize,
}

struct TextStream<'a> {
    decoder: ByteLevelDecoder<'a>,
    markers: Option<(u32, u32)>,
    thinking: bool,
    after_think: bool,
    stops: &'a [String],
    pending: StopText,
    matched_stop: Option<&'a str>,
    parser: Option<Qwen4StreamParser<'a>>,
    has_calls: bool,
    event: &'a mut dyn FnMut(StreamEvent) -> bool,
}

impl<'a> TextStream<'a> {
    fn new(
        tokenizer: &'a BareTokenizer,
        markers: Option<(u32, u32)>,
        thinking: bool,
        stops: &'a [String],
        tools: &'a [Value],
        event: &'a mut dyn FnMut(StreamEvent) -> bool,
    ) -> Result<Self, String> {
        Ok(Self {
            decoder: tokenizer.byte_level_decoder()?,
            markers,
            thinking,
            after_think: false,
            stops,
            pending: StopText::default(),
            matched_stop: None,
            parser: (!tools.is_empty()).then(|| {
                static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
                let id = NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                Qwen4StreamParser::for_tool_content(
                    tools,
                    format!("call_{}_{id}", std::process::id()),
                )
            }),
            has_calls: false,
            event,
        })
    }

    fn emit(&mut self, text: String) -> bool {
        if text.is_empty() {
            return true;
        }
        if self.thinking {
            return (self.event)(StreamEvent::Reasoning(text));
        }
        let Some(parser) = &mut self.parser else {
            return (self.event)(StreamEvent::Content(text));
        };
        let events = parser.push(&text);
        self.emit_parsed(events)
    }

    fn emit_parsed(&mut self, events: Vec<Qwen4StreamEvent>) -> bool {
        events.into_iter().all(|ev| {
            (self.event)(match ev {
                Qwen4StreamEvent::ToolCall {
                    index,
                    id,
                    name,
                    arguments,
                } => {
                    self.has_calls = true;
                    StreamEvent::ToolCall {
                        index,
                        id,
                        name,
                        arguments,
                    }
                }
                Qwen4StreamEvent::Content(s) => StreamEvent::Content(s),
                Qwen4StreamEvent::Reasoning(s) => StreamEvent::Reasoning(s),
            })
        })
    }

    fn finish_tools(&mut self) -> bool {
        self.parser
            .take()
            .is_none_or(|mut parser| self.emit_parsed(parser.finish()))
    }

    fn delta(&mut self, mut text: String) -> bool {
        if self.after_think {
            text = text.trim_start_matches('\n').to_owned();
            self.after_think = text.is_empty();
        }
        let (ready, stop) = self.pending.push(text, self.stops);
        self.matched_stop = stop;
        if !self.emit(ready) {
            return false;
        }
        if stop.is_some() {
            self.finish_tools();
            return false;
        }
        true
    }

    fn finish_field(&mut self) -> bool {
        let tail = self.decoder.finish();
        if !self.delta(tail) {
            return false;
        }
        let partial_stop = std::mem::take(&mut self.pending.0);
        self.emit(partial_stop)
    }

    fn push(&mut self, id: u32) -> Result<bool, String> {
        if is_generation_eos(id) {
            if self.finish_field() {
                self.finish_tools();
            }
            return Ok(false);
        }
        if let Some((start, end)) = self.markers {
            if id == start || id == end {
                if !self.finish_field() {
                    return Ok(false);
                }
                if let Some(parser) = &mut self.parser {
                    let events = parser.end_content_span();
                    if !self.emit_parsed(events) {
                        return Ok(false);
                    }
                }
                self.thinking = id == start;
                self.after_think = !self.thinking;
                return Ok(true);
            }
        }
        let delta = self.decoder.step(id)?;
        Ok(self.delta(delta))
    }
}

fn prefill_chunks(suffix: &[u32], thinking: bool, slots: usize) -> impl Iterator<Item = &[u32]> {
    // The newline after <think> merges with the next newline if the client
    // omits reasoning on the following turn. Save the stable boundary too,
    // but give the prompt end priority when there's only one slot.
    let tail = usize::from(thinking && slots >= 2 && !suffix.is_empty());
    let (body, end) = suffix.split_at(suffix.len() - tail);
    body.chunks(PREFILL_CHUNK).chain(end.chunks(PREFILL_CHUNK))
}

impl Backend {
    /// Store the last turn on SSD, if that is enabled.
    fn save_turn(&mut self) -> bool {
        if !std::mem::take(&mut self.unsaved) || self.engine.resident().is_empty() {
            return false;
        }
        let Some(ssd) = &mut self.ssd else { return false };
        let stored = ssd.with_live(&mut self.engine, |cache, source| {
            cache.spill_from(0, source).map_err(|e| e.to_string())
        });
        stored.and_then(|stored| stored).unwrap_or_else(|e| {
            eprintln!("[qwen35-prefix-cache] SSD spill failed: {e}");
            false
        })
    }

    /// Make the live state the longest prefix of `ids` in memory or on SSD. Returns its length
    /// and whether it came from SSD.
    fn prepare(&mut self, ids: &[u32], greedy: bool) -> Result<(usize, bool), String> {
        let mut reuse = self.engine.begin_request(ids, greedy)?;
        let mut restored = false;
        let Some(ssd) = &mut self.ssd else { return Ok((reuse, false)) };
        if let Some(hit) = ssd.lookup(ids, reuse, greedy) {
            let result = ssd.restore_hit(&mut self.engine, &hit);
            restored = result.is_ok();
            if let Err(e) = result {
                eprintln!("[qwen35-prefix-cache] SSD restore failed: {e}");
            }
            // A restore that failed early left the request as it was.
            if restored || reuse == 0 || self.engine.pos() != reuse {
                reuse = self.engine.begin_request(ids, greedy)?;
            }
        }
        // The rows from here on are about to be replaced.
        invalidate_page_meta_from_pos(&mut ssd.table, reuse);
        Ok((reuse, restored && reuse > 0))
    }

    /// Run the tokens of a checkpoint as a prompt, and commit them.
    fn reprefill(&mut self, tokens: &[u32]) -> Result<(), String> {
        self.engine.reset_caches()?;
        self.engine.begin_request(tokens, true)?;
        for chunk in tokens.chunks(PREFILL_CHUNK) {
            self.engine.prefill(chunk)?;
            self.engine.checkpoint()?;
        }
        self.engine.finish_request(tokens, &[])
    }

    fn generate(
        &mut self,
        ids: &[u32],
        output: Output<'_>,
        cancelled: &dyn Fn() -> bool,
        event: &mut dyn FnMut(StreamEvent) -> bool,
    ) -> Result<(GenOutput, GenerateStats), String> {
        if ids.is_empty() || ids.len() > self.engine.max_seq_len() {
            return Err(format!(
                "prompt length {} outside 1..={}",
                ids.len(),
                self.engine.max_seq_len()
            ));
        }
        let started = Instant::now();
        self.save_turn();
        self.sampler = None;
        let (cached_tokens, ssd_restored) = self.prepare(ids, output.sampling.is_greedy())?;
        let seeded = v2::fixed_seed(output.sampling);
        if !event(StreamEvent::Start {
            prompt_tokens: ids.len(),
            cached_tokens,
        }) {
            return Err("request cancelled".into());
        }
        let mut first = None;
        for chunk in prefill_chunks(
            &ids[cached_tokens..],
            output.thinking,
            self.engine.prefix_slots(),
        ) {
            if cancelled() {
                return Err("request cancelled".into());
            }
            first = Some(self.engine.prefill(chunk)?);
            if !event(StreamEvent::PrefillTokens(chunk.len())) {
                return Err("request cancelled".into());
            }
            self.engine.checkpoint()?;
        }
        if cancelled() {
            return Err("request cancelled".into());
        }
        let first = first.unwrap_or_else(|| {
            bare_model::engine::argmax_f32(&self.engine.logits()[..self.engine.vocab_size()]) as u32
        });
        let mut connected = true;
        let tracer = Tracer::new(&self.tap, |ids| self.tokenizer.decode(ids, false).ok());
        let mut send = |ev| {
            tracer.observe(&ev);
            connected = connected && event(ev);
            connected
        };
        let markers = output.chat.then_some((self.think_start, self.think_end));
        let mut text = TextStream::new(
            &self.tokenizer,
            markers,
            output.thinking,
            &output.sampling.stop,
            output.tools,
            &mut send,
        )?;
        let mut error = None;
        let mut ttft_ms = None;
        let mut running = true;
        let gen = generate_prefilled_stream(
            &mut self.engine,
            output.sampling.history(ids),
            first,
            output.max_tokens,
            &seeded,
            &mut |tokens| {
                for &id in tokens {
                    if cancelled() {
                        return false;
                    }
                    if ttft_ms.is_none() {
                        ttft_ms = Some(started.elapsed().as_secs_f64() * 1000.);
                    }
                    if !(text.event)(StreamEvent::OutputTokens(1)) {
                        running = false;
                        return false;
                    }
                    let pushed = text.push(id);
                    let in_tool = text.parser.as_ref().is_some_and(Qwen4StreamParser::in_tool_call);
                    tracer.token(id, in_tool, text.event);
                    match pushed {
                        Ok(true) => {}
                        Ok(false) => {
                            running = false;
                            return false;
                        }
                        Err(e) => {
                            error = Some(e);
                            return false;
                        }
                    }
                }
                true
            },
            started,
        )?;
        if let Some(e) = error {
            return Err(e);
        }
        if running && !cancelled() && text.finish_field() {
            text.finish_tools();
        }
        tracer.finish(text.event);
        let eos = gen
            .token_ids
            .last()
            .is_some_and(|&id| is_generation_eos(id));
        let stats = GenerateStats {
            solospec: solospec_stats(&self.engine, output.sampling),
            prompt_tokens: ids.len(),
            cached_tokens,
            prefix_cache_hit: (self.engine.prefix_slots() > 0).then_some(cached_tokens > 0),
            completion_tokens: gen.token_ids.len(),
            ttft_ms,
            finish_reason: if text.has_calls {
                "tool_calls"
            } else if eos || text.matched_stop.is_some() {
                "stop"
            } else {
                "length"
            }
            .into(),
            stop_sequence: text.matched_stop.map(str::to_owned),
            decode_tok_s: Some(gen.decode_tok_s),
            ssd_restored,
            ..Default::default()
        };
        if connected && !cancelled() {
            self.engine.finish_request(ids, &gen.token_ids)?;
            if self.ssd.is_some() {
                self.unsaved = true;
                let pos = self.engine.pos();
                self.sampler = v2::reply_sampler(output.sampling, &seeded, ids, &gen.token_ids, false, pos);
            }
        }
        Ok((gen, stats))
    }
}

impl Backend {
    fn prompt_validator(&self, count_only: bool) -> RequestValidator {
        let vocab = self.engine.vocab_size();
        let capacity = self.engine.max_seq_len();
        let tokenizer = self.tokenizer.clone();
        let template = self.template.clone();
        Arc::new(move |params| {
            if !params.unsupported_options.is_empty() {
                return Err(format!(
                    "unsupported qwen3_5 request options: {}",
                    params.unsupported_options.join(", ")
                ));
            }
            let ids = request_ids(params, &tokenizer, &template)?;
            if ids.is_empty() || (!count_only && ids.len() > capacity) {
                return Err(format!(
                    "prompt length {} outside 1..={capacity}",
                    ids.len()
                ));
            }
            if let Some(id) = ids.iter().find(|&&id| id as usize >= vocab) {
                return Err(format!(
                    "invalid qwen3_5 token ID {id}; vocabulary size {vocab}"
                ));
            }
            if let Cow::Owned(ids) = ids {
                params.prompt_ids = Some(ids);
            }
            Ok(())
        })
    }
}

impl InferenceBackend for Backend {
    fn set_xray_active(&mut self, active: Arc<AtomicUsize>) {
        self.tap = Tap::new(active);
        self.engine.set_xray(self.tap.clone());
    }

    fn reports_xray(&self) -> bool {
        true
    }

    fn max_seq_len(&self) -> Option<usize> {
        Some(self.engine.max_seq_len())
    }

    fn solospec_loaded(&self) -> bool {
        self.engine.solospec_trees().is_some()
    }

    fn strict_text_api() -> bool {
        true
    }

    fn model_id(&self) -> &str {
        &self.model_id
    }

    fn request_validator(&self) -> RequestValidator {
        self.prompt_validator(false)
    }

    fn count_tokens_validator(&self) -> Option<RequestValidator> {
        Some(self.prompt_validator(true))
    }

    fn count_tokens(&mut self, params: &GenerateParams) -> Result<usize, String> {
        Ok(request_ids(params, &self.tokenizer, &self.template)?.len())
    }

    fn generate_stream(
        &mut self,
        params: &GenerateParams,
        event: &mut dyn FnMut(StreamEvent) -> bool,
    ) -> Result<GenerateStats, String> {
        self.generate_cancellable(params, &|| false, event)
    }

    fn generate_cancellable(
        &mut self,
        params: &GenerateParams,
        cancelled: &dyn Fn() -> bool,
        event: &mut dyn FnMut(StreamEvent) -> bool,
    ) -> Result<GenerateStats, String> {
        let ids = request_ids(params, &self.tokenizer, &self.template)?;
        let (tools, required) = selected_tools(params)?;
        let sampling = crate::sampling_params(params);
        let output = Output {
            chat: params.is_chat,
            tools,
            thinking: params.is_chat && params.reasoning_effort > 0.,
            max_tokens: params.max_tokens,
            sampling: &sampling,
        };
        let (_, stats) = self.generate(&ids, output, cancelled, event)?;
        if required && stats.finish_reason != "tool_calls" && !cancelled() {
            self.unsaved = false;
            self.sampler = None;
            self.engine.reset_caches()?;
            return Err("qwen3_5 finished without the requested tool call".into());
        }
        Ok(stats)
    }

    fn after_turn(&mut self) -> bool {
        self.save_turn()
    }

    fn save_checkpoint(&mut self, req: &SaveCheckpointRequest) -> Result<SaveCheckpointResponse, CheckpointError> {
        let Some(ssd) = &mut self.ssd else { return Err(CheckpointError::Unsupported) };
        if self.engine.resident().is_empty() {
            return Err(v2::nothing_to_save());
        }
        let sampler = self.sampler.clone();
        ssd.with_live(&mut self.engine, |cache, source| {
            source.set_sampler(sampler);
            cache.save_from(0, source, req)
        })
        .map_err(CheckpointError::Io)?
    }

    /// If only the tokens of the checkpoint are usable, this runs them as a prompt, so the engine
    /// holds the conversation either way. `reprefill_tokens` then counts tokens that have run
    /// already, and the sampler is lost.
    fn restore_checkpoint(
        &mut self,
        req: &RestoreCheckpointRequest,
    ) -> Result<RestoreCheckpointResponse, CheckpointError> {
        if self.ssd.is_none() {
            return Err(CheckpointError::Unsupported);
        }
        self.save_turn();
        let Some(ssd) = &mut self.ssd else { return Err(CheckpointError::Unsupported) };
        let restored = ssd.restore(&mut self.engine, req);
        if self.engine.resident().is_empty() {
            self.sampler = None;
        }
        let (report, sampler) = restored?;
        if report.achieved_tier == GuaranteeTier::ContextOnly {
            let tokens = &report.committed_tokens;
            check_reprefill(tokens, self.engine.max_seq_len(), self.engine.vocab_size())?;
            ssd.table.reset_all();
            self.sampler = None;
            self.reprefill(tokens).map_err(CheckpointError::Io)?;
        } else {
            self.sampler = sampler;
        }
        Ok(v2::restore_response(&report))
    }

    fn list_checkpoints(&self) -> Result<Vec<CheckpointSummaryDto>, CheckpointError> {
        self.ssd.as_ref().ok_or(CheckpointError::Unsupported)?.cache.list()
    }

    fn verify_checkpoint(&self, selector: &CheckpointSelectorDto) -> Result<VerifyCheckpointResponse, CheckpointError> {
        self.ssd.as_ref().ok_or(CheckpointError::Unsupported)?.cache.verify(selector)
    }

    fn unpin_checkpoint(&mut self, selector: &CheckpointSelectorDto) -> Result<(), CheckpointError> {
        self.ssd.as_mut().ok_or(CheckpointError::Unsupported)?.cache.unpin(selector)
    }
}

pub(super) fn run(
    dir: &Path,
    context: Option<usize>,
    mem: MemoryGuardConfig,
    prompt: Prompt,
    max_tokens: usize,
    sampling: &SamplingParams,
    accelerator: &Accelerator,
) -> Result<(), String> {
    prompt.validate()?;
    let mut backend = Backend::load_with_slots(dir, context, mem, accelerator, Some(0), None)?;
    let ids = prompt.encode(&backend)?;
    let mut text = String::new();
    let mut reasoning = String::new();
    let output = Output {
        chat: prompt.effort.is_some(),
        tools: &[],
        thinking: prompt.effort.is_some_and(|e| e > 0.),
        max_tokens,
        sampling,
    };
    let (gen, stats) = backend.generate(&ids, output, &|| false, &mut |ev| {
        match ev {
            StreamEvent::Content(s) => text.push_str(&s),
            StreamEvent::Reasoning(s) => reasoning.push_str(&s),
            _ => {}
        }
        true
    })?;
    print_metrics(ids.len(), &gen);
    if let Some(counts) = stats.solospec {
        println!("{}", solospec_label(counts));
    }
    println!("Token IDs: {:?}", gen.token_ids);
    if !reasoning.is_empty() {
        println!("Reasoning: {reasoning}");
    }
    println!("Output: {text}");
    Ok(())
}

fn print_metrics(prompt_tokens: usize, gen: &GenOutput) {
    println!(
        "Prompt Toks: {prompt_tokens}\nGenerated Toks: {}",
        gen.token_ids.len()
    );
    println!(
        "Prefill: {:.1} ms\nDecode: {:.1} ms ({:.2} tok/s)",
        gen.prefill_ms, gen.decode_ms, gen.decode_tok_s
    );
}

pub(super) struct BenchOptions<'a> {
    pub tokens: usize,
    pub warmup: usize,
    pub iters: usize,
    pub presentation: crate::bench_cli::Presentation,
    pub json_out: Option<&'a str>,
    pub model: &'a Path,
}

pub(super) fn bench(
    dir: &Path,
    context: Option<usize>,
    mem: MemoryGuardConfig,
    prompt: Prompt,
    accelerator: &Accelerator,
    opts: BenchOptions<'_>,
) -> Result<String, String> {
    prompt.validate()?;
    let start = Instant::now();
    let mut backend = Backend::load_with_slots(dir, context, mem, accelerator, Some(0), None)?;
    let cold_load_ms = start.elapsed().as_secs_f64() * 1000.;
    let ids = prompt.encode(&backend)?;
    let linear = match accelerator {
        Accelerator::Mtp(_) => Some("MTP"),
        Accelerator::Dflash2(_) => Some("DFlash2"),
        _ => None,
    };
    bench_engine(dir, &mut backend.engine, &ids, cold_load_ms, opts, linear, |engine, sampling| {
        let (p, a) = match accelerator {
            Accelerator::Mtp(_) => engine.mtp_counts(),
            Accelerator::Dflash2(_) => engine.dflash2_counts(),
            _ => (0, 0),
        };
        // The chain drafters keep no round count.
        (p, a, 0, solospec_stats(engine, sampling))
    })
}

pub(super) fn bench_engine<E: BareModelEngine>(
    dir: &Path,
    engine: &mut E,
    ids: &[u32],
    cold_load_ms: f64,
    opts: BenchOptions<'_>,
    linear: Option<&'static str>,
    // Proposed and accepted tokens, speculative rounds (0 if not counted), SoloSpec counts.
    stats: impl Fn(&E, &SamplingParams) -> (usize, usize, usize, Option<SoloSpecStats>),
) -> Result<String, String> {
    use crate::bench_cli;
    let sampling = SamplingParams::default();
    for _ in 0..opts.warmup {
        engine.reset_caches()?;
        generate_stream(engine, ids, opts.tokens.min(16), &sampling, &mut |_| true)?;
    }
    let mut iterations = Vec::new();
    let mut hashes = Vec::new();
    let (mut proposed, mut accepted) = (0, 0);
    let mut accepted_per_round = Vec::new();
    for _ in 0..opts.iters {
        engine.reset_caches()?;
        let gen = generate_stream(engine, ids, opts.tokens, &sampling, &mut |_| true)?;
        hashes.push(format!("{:016x}", super::fnv1a_tokens(&gen.token_ids)));
        let (p, a, rounds, solospec) = stats(engine, &sampling);
        proposed += p;
        accepted += a;
        accepted_per_round.extend((rounds > 0).then(|| a as f64 / rounds as f64));
        iterations.push(bench_cli::IterStat {
            solospec,
            prompt_tokens: ids.len(),
            cached_tokens: 0,
            output_tokens: gen.token_ids.len(),
            decode_tok_s: gen.decode_tok_s,
            ttft_ms: gen.prefill_ms,
            took_ms: gen.prefill_ms + gen.decode_ms,
            prefill_tok_s: ids.len() as f64 * 1000. / gen.prefill_ms.max(f64::EPSILON),
            accept_rate_pct: 100. * a as f64 / p.max(1) as f64,
            mean_k: 0.,
            decode_gpu_joules: None,
            decode_gpu_watts: None,
            gpu_tok_per_j: None,
            gpu_energy_method: None,
        });
    }
    let mut provenance = bench_cli::local_provenance(dir, linear.is_some());
    provenance.linear_drafter = linear;
    provenance.model = bench_cli::path_label(opts.model);
    provenance.max_ctx = Some(engine.max_seq_len());
    let mut json = bench_cli::single_json(&iterations, opts.warmup, &mut provenance);
    bench_cli::set_accepted_per_round(&mut json, &accepted_per_round);
    json["cold_load_ms"] = json!(cold_load_ms);
    json["output_hashes"] = json!(hashes);
    let hash = if hashes.iter().all(|h| h == &hashes[0]) {
        hashes[0].clone()
    } else {
        "varies".to_owned()
    };
    json["output_hash"] = json!(hash);
    let mut prefix = format!("Output Hash: {hash}\n");
    if let Some(name) = linear {
        prefix.push_str(&format!("{name} drafts accepted: {accepted}/{proposed}\n"));
    }
    let report = bench_cli::LocalReport {
        model_id: provenance.model.clone(),
        mode_summary: bench_cli::join_mode("local", &[], opts.warmup, opts.iters),
        iterations,
        cold_load_ms,
        output_hash: Some(hash),
        provenance,
        json,
        presentation: opts.presentation,
    };
    let text = match opts.json_out {
        Some(path) => bench_cli::render_local_file(report, path)?,
        None => bench_cli::render_local(report),
    };
    Ok(prefix + &text)
}

pub(super) fn load_chat(
    dir: &Path,
    model_id: String,
    context: Option<usize>,
    mem: MemoryGuardConfig,
    accelerator: &Accelerator,
    ssd: Option<SsdCacheConfig>,
) -> Result<(Box<dyn InferenceBackend>, usize), String> {
    let mut backend = Backend::load_with_slots(dir, context, mem, accelerator, None, ssd)?;
    backend.model_id = model_id;
    let capacity = backend.engine.max_seq_len();
    Ok((Box::new(backend), capacity))
}

pub(super) fn serve(
    dir: &Path,
    opts: super::EngineOptions,
    bind: &str,
    model_id: String,
    config: ServeConfig,
    accelerator: &Accelerator,
    prefix_slots: Option<usize>,
) -> Result<(), String> {
    let ssd = opts.ssd_config()?.or_else(SsdCacheConfig::from_env);
    let mut backend = Backend::load_with_slots(
        dir,
        opts.max_seq_len,
        opts.mem_cfg,
        accelerator,
        prefix_slots,
        ssd,
    )?;
    backend.model_id = model_id;
    if config.on_listening.is_none() {
        println!("bare serve listening on http://{bind} (qwen3_5 text, {accelerator:?})");
    }
    serve_http_with_config(bind, backend, config)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ssd_flags_are_for_serving_only() {
        let observed = |flag: &str| {
            let mut flags = TargetOnlyFlags::default();
            flags.observe(flag);
            flags
        };
        let error = |flag: &str| Err(format!("qwen3_5 target-only text inference does not support {flag}"));
        for flag in ["--ssd-cache-dir", "--ssd-cache-gb"] {
            let flags = observed(flag);
            assert_eq!(flags.check_serving(), Ok(()));
            assert_eq!(flags.check(), error(flag));
            assert!(flags.check_muse(true).unwrap_err().ends_with(flag));
        }
        for flag in [
            "--fp8-dense", "--lora", "--json-schema", "--draft-steps", "--system", "--image", "--exact-prefill",
            "--prefill-chunk", "--shortlist-len", "--no-shortlist", "--default-lora", "--lora-scale",
            "--lora-merge", "--verify-baseline",
        ] {
            let mut flags = observed(flag);
            flags.observe("--ssd-cache-dir");
            assert_eq!(flags.check_serving(), error(flag));
            assert_eq!(flags.check(), error(flag));
        }
        assert_eq!(TargetOnlyFlags::default().check(), Ok(()));
    }

    #[test]
    fn qwen35_thinking_turn_retains_the_stable_chat_prefix() {
        // The pinned template appends <think>\n. When the client omits the
        // reasoning, the next prompt instead contains <think>\n\n</think>.
        let prompt = [248045, 74455, 198, 248068, 198];
        let next = [248045, 74455, 198, 248068, 271, 248069, 271];
        let common = prompt
            .iter()
            .zip(next.iter())
            .take_while(|(a, b)| a == b)
            .count();
        let chunks: Vec<_> = prefill_chunks(&prompt, true, 2).collect();
        assert_eq!(chunks[0], &prompt[..common]);
        assert_eq!(chunks.concat(), prompt);
        assert_eq!(prefill_chunks(&prompt, true, 1).count(), 1);
        assert_eq!(prefill_chunks(&prompt, false, 2).count(), 1);
        assert_eq!(prefill_chunks(&[], true, 2).count(), 0);
    }

    #[test]
    #[ignore = "requires GB10 and pinned Qwen3.8 target"]
    fn qwen35_prefix_reuse() {
        check_prefix_reuse(Accelerator::Target);
    }

    #[test]
    #[ignore = "requires GB10 and pinned Qwen3.8 target"]
    fn qwen35_prefix_chat_without_returned_reasoning() {
        let dir = std::env::var("BARE_QWEN35_MODEL").unwrap();
        let mut backend = Backend::load(
            Path::new(&dir),
            Some(512),
            Default::default(),
            &Accelerator::Target,
        )
        .unwrap();
        let mut params = GenerateParams {
            is_chat: true,
            messages: vec![json!({"role":"user","content":"Name one planet."})],
            reasoning_effort: 0.9,
            max_tokens: 4,
            ..Default::default()
        };
        let first = backend.generate_stream(&params, &mut |_| true).unwrap();
        params.messages.extend([
            json!({"role":"assistant","content":"Mars."}),
            json!({"role":"user","content":"And another?"}),
        ]);
        let next = backend.generate_stream(&params, &mut |_| true).unwrap();
        assert!(next.cached_tokens >= first.prompt_tokens - 1, "{next:?}");
        backend.engine.configure_prefix_cache(Some(0)).unwrap();
        for _ in 0..2 {
            let uncached = backend.generate_stream(&params, &mut |_| true).unwrap();
            assert_eq!(uncached.cached_tokens, 0);
            assert_eq!(uncached.prefix_cache_hit, None);
        }
    }

    #[test]
    #[ignore = "requires GB10, Qwen3.8, SoloSpec and DFlash2"]
    fn qwen35_prefix_reuse_drafters() {
        check_prefix_reuse(Accelerator::Mtp(3));
        check_prefix_reuse(Accelerator::SoloSpec(
            std::env::var("BARE_QWEN35_SOLOSPEC").unwrap().into(),
        ));
        check_prefix_reuse(Accelerator::Dflash2(
            std::env::var("BARE_QWEN35_DFLASH2").unwrap().into(),
        ));
    }

    fn check_prefix_reuse(accelerator: Accelerator) {
        let dir = std::env::var("BARE_QWEN35_MODEL").unwrap();
        let mut backend = Backend::load(
            Path::new(&dir),
            Some(2304),
            Default::default(),
            &accelerator,
        )
        .unwrap();
        let mut prompt = vec![198; 2048];
        prompt.extend(
            backend
                .tokenizer
                .encode("Count to 100: 1, 2, 3,", false)
                .unwrap(),
        );
        let run = |backend: &mut Backend, ids: &[u32], expected: usize| {
            let mut start = None;
            let mut work = 0;
            let output = Output {
                chat: false,
                tools: &[],
                thinking: false,
                max_tokens: 12,
                sampling: &SamplingParams {
                    temperature: 0.,
                    ..Default::default()
                },
            };
            let (gen, stats) = backend
                .generate(ids, output, &|| false, &mut |event| {
                    match event {
                        StreamEvent::Start {
                            prompt_tokens,
                            cached_tokens,
                        } => start = Some((prompt_tokens, cached_tokens)),
                        StreamEvent::PrefillTokens(n) => work += n,
                        _ => {}
                    }
                    true
                })
                .unwrap();
            eprintln!(
                "{accelerator:?}: {} prompt, {} cached, {:.2} ms TTFT",
                ids.len(),
                stats.cached_tokens,
                stats.ttft_ms.unwrap()
            );
            assert_eq!(stats.cached_tokens, expected);
            assert_eq!(stats.prefix_cache_hit, Some(expected > 0));
            assert_eq!(start, Some((ids.len(), expected)));
            assert_eq!(work, ids.len() - expected);
            assert_eq!(backend.engine.pos(), ids.len() + gen.token_ids.len() - 1);
            (gen.token_ids, stats.solospec)
        };
        let cold = run(&mut backend, &prompt, 0);
        assert_eq!(run(&mut backend, &prompt, prompt.len()), cold);
        let mut longer = prompt.clone();
        longer.extend(&cold.0);
        longer.extend([11, 220]);
        let continued = run(&mut backend, &longer, prompt.len() + cold.0.len() - 1);
        let mut branch = prompt.clone();
        branch[2048] = 42;
        let branched = run(&mut backend, &branch, 2048);
        backend.engine.reset_caches().unwrap();
        assert_eq!(run(&mut backend, &branch, 0).0, branched.0);
        backend.engine.reset_caches().unwrap();
        assert_eq!(run(&mut backend, &longer, 0).0, continued.0);

        let params = GenerateParams {
            prompt_ids: Some(prompt.clone()),
            max_tokens: 4,
            ..Default::default()
        };
        backend.engine.reset_caches().unwrap();
        // Disconnect after one checkpoint has already been copied.
        assert!(backend
            .generate_stream(&params, &mut |ev| !matches!(
                ev,
                StreamEvent::PrefillTokens(n) if n < PREFILL_CHUNK
            ))
            .is_err());
        assert_eq!(run(&mut backend, &prompt, 0), cold);
        let _ = backend.generate_stream(&params, &mut |ev| {
            !matches!(ev, StreamEvent::OutputTokens(_))
        });
        assert_eq!(run(&mut backend, &prompt, 0), cold);
        if matches!(accelerator, Accelerator::Mtp(_) | Accelerator::Dflash2(_)) {
            let sampled = GenerateParams {
                temperature: 0.7,
                top_p: 1.,
                ..params
            };
            backend.generate_stream(&sampled, &mut |_| true).unwrap();
            assert_eq!(run(&mut backend, &prompt, 0), cold);
        }
    }

    /// A conversation continues from SSD after a restart with the tokens of a cold run.
    #[test]
    #[ignore = "requires GB10 and pinned Qwen3.8 target"]
    fn qwen35_ssd_restart() {
        let dir = std::env::var("BARE_QWEN35_MODEL").unwrap();
        let ssd = std::env::temp_dir().join(format!("bare-qwen35-ssd-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&ssd);
        let load = |ssd: Option<SsdCacheConfig>| {
            let (context, target) = (Some(1024), &Accelerator::Target);
            Backend::load_with_slots(Path::new(&dir), context, Default::default(), target, None, ssd).unwrap()
        };
        let cfg = || Some(SsdCacheConfig::new(&ssd, 4 << 30));
        let mut params = GenerateParams {
            prompt_ids: Some((1000..1200).collect()),
            max_tokens: 12,
            ..Default::default()
        };
        let mut backend = load(cfg());
        backend.generate_stream(&params, &mut |_| true).unwrap();
        assert!(backend.after_turn());
        let held = backend.engine.resident().to_vec();
        drop(backend);
        params.prompt_ids = Some([&held[..], &[11, 220]].concat());
        let mut backend = load(cfg());
        let warm = backend.generate_stream(&params, &mut |_| true).unwrap();
        assert_eq!((warm.ssd_restored, warm.cached_tokens), (true, held.len()));
        let restored = backend.engine.resident().to_vec();
        drop(backend);
        let mut backend = load(None);
        backend.generate_stream(&params, &mut |_| true).unwrap();
        assert_eq!(backend.engine.resident(), restored);
        let _ = std::fs::remove_dir_all(&ssd);
    }

    #[test]
    fn tool_choice_selects_the_same_schema_for_prompt_and_output() {
        let tools = vec![
            json!({"type":"function","function":{"name":"read"}}),
            json!({"type":"function","function":{"name":"list"}}),
        ];
        let mut params = GenerateParams {
            is_chat: true,
            tools: Some(tools.clone()),
            ..Default::default()
        };
        assert_eq!(selected_tools(&params).unwrap(), (&tools[..], false));
        params.tool_choice = Some(json!("none"));
        assert_eq!(selected_tools(&params).unwrap(), (&tools[..0], false));
        params.tool_choice = Some(json!({"type":"function","function":{"name":"list"}}));
        assert_eq!(selected_tools(&params).unwrap(), (&tools[1..], true));
        params.tool_choice = Some(json!({"type":"function","function":{"name":"other"}}));
        assert!(selected_tools(&params).is_err());
        params.tool_choice = Some(json!("bad"));
        assert!(selected_tools(&params).is_err());
        params.tool_choice = Some(json!("required"));
        assert_eq!(selected_tools(&params).unwrap(), (&tools[..], true));
        params.tools = None;
        assert!(selected_tools(&params).is_err());
    }

    #[test]
    fn tool_choice_rejects_ambiguous_names() {
        let read = json!({"type":"function","function":{"name":"read"}});
        let params = GenerateParams {
            tools: Some(vec![read.clone(), read.clone()]),
            tool_choice: Some(read),
            ..Default::default()
        };
        assert!(selected_tools(&params).is_err());
    }

    #[test]
    fn tool_schema_rejects_invalid_required_lists() {
        for required in [json!("path"), json!([42]), json!(["path", "path"])] {
            let params = GenerateParams {
                tools: Some(vec![json!({"type":"function","function":{
                    "name":"read","parameters":{"required":required}
                }})]),
                ..Default::default()
            };
            assert!(selected_tools(&params).is_err(), "{required}");
        }
    }

    #[test]
    #[ignore = "requires pinned BARE_QWEN35_MODEL tokenizer (CPU only)"]
    fn tool_stream_keeps_reasoning_and_stops_out_of_calls() {
        let tok = BareTokenizer::from_dir(std::env::var("BARE_QWEN35_MODEL").unwrap()).unwrap();
        let tools = [
            json!({"type":"function","function":{"name":"read","parameters":{
                "properties":{"path":{"type":"string"},"line":{"type":"integer"}},"required":["path"]
            }}}),
        ];
        let call = concat!(
            "<tool_call>\n<function=read>\n<parameter=path>\n42\n</parameter>\n",
            "<parameter=line>\n7\n</parameter>\n</function>\n</tool_call>"
        );
        let render = |text: &str, enabled: bool, stops: &[String]| {
            let (mut reason, mut content, mut calls) = (String::new(), String::new(), Vec::new());
            let mut emit = |ev| {
                match ev {
                    StreamEvent::Reasoning(r) => reason.push_str(&r),
                    StreamEvent::Content(c) => content.push_str(&c),
                    StreamEvent::ToolCall {
                        index,
                        id,
                        name,
                        arguments,
                    } => calls.push((index, id, name, arguments)),
                    _ => panic!("unexpected stream event"),
                }
                true
            };
            let mut stream = TextStream::new(
                &tok,
                Some((248068, 248069)),
                true,
                stops,
                if enabled { &tools } else { &[] },
                &mut emit,
            )
            .unwrap();
            if tok
                .encode(text, false)
                .unwrap()
                .iter()
                .all(|&id| stream.push(id).unwrap())
            {
                stream.finish_field();
            }
            (reason, content, calls)
        };
        let (reason, content, calls) = render(
            &format!("{call}</think>\n\nok{call}\n{call}<|im_end|>"),
            true,
            &[],
        );
        assert_eq!((reason.as_str(), content.as_str()), (call, "ok"));
        assert_eq!(calls.len(), 2);
        assert_ne!(calls[0].1, calls[1].1);
        for (i, (index, id, name, args)) in calls.iter().enumerate() {
            assert_eq!(i, *index);
            assert!(!id.is_empty());
            assert_eq!(name, "read");
            assert_eq!(
                serde_json::from_str::<serde_json::Value>(args).unwrap(),
                json!({"path":"42","line":7})
            );
        }
        assert_eq!(render(&format!("</think>{call}"), false, &[]).1, call);
        let interrupted = call.replace("42", "a<think>interruption</think>b");
        let (reason, _, calls) = render(
            &format!("</think>{call}{interrupted}{call}<|im_end|>"),
            true,
            &[],
        );
        assert_eq!(reason, "interruption");
        assert_eq!(calls.len(), 2, "{calls:?}");
        assert_eq!((calls[0].0, calls[1].0), (0, 1));
        assert_eq!(calls[0].3, calls[1].3);
        assert!(
            render(&format!("</think>{call}"), true, &["</function>".into()])
                .2
                .is_empty()
        );
        for bad in [
            call.replace("read", "other"),
            call.replace("</parameter>", ""),
            call.replace("</tool_call>", ""),
        ] {
            assert!(render(&format!("</think>{bad}"), true, &[]).2.is_empty());
        }
    }

    #[test]
    #[ignore = "requires GB10 and pinned BARE_QWEN35_MODEL"]
    fn qwen35_stream_reports_each_prefill_chunk_and_live_output() {
        let dir = std::env::var("BARE_QWEN35_MODEL").unwrap();
        let mut backend = Backend::load(
            Path::new(&dir),
            Some(PREFILL_CHUNK + 32),
            Default::default(),
            &Accelerator::Target,
        )
        .unwrap();
        let mut ids = vec![198; PREFILL_CHUNK];
        ids.extend([16, 11, 220]);
        let params = GenerateParams {
            prompt_ids: Some(ids),
            max_tokens: 4,
            ..Default::default()
        };
        let mut counts = Vec::new();
        let stats = backend
            .generate_stream(&params, &mut |event| {
                match event {
                    StreamEvent::PrefillTokens(n) => counts.push(("prompt", n)),
                    StreamEvent::OutputTokens(n) => counts.push(("output", n)),
                    _ => {}
                }
                true
            })
            .unwrap();
        let mut expected = vec![("prompt", PREFILL_CHUNK), ("prompt", 3)];
        assert!(stats.completion_tokens > 0);
        expected.extend(vec![("output", 1); stats.completion_tokens]);
        assert_eq!(counts, expected);

        let full = GenerateParams {
            prompt_ids: Some(vec![198; PREFILL_CHUNK + 32]),
            ..params
        };
        let mut chunks = Vec::new();
        let stats = backend
            .generate_stream(&full, &mut |event| {
                if let StreamEvent::PrefillTokens(n) = event {
                    chunks.push(n);
                }
                true
            })
            .unwrap();
        assert_eq!(stats.completion_tokens, 0);
        assert_eq!(stats.cached_tokens, PREFILL_CHUNK);
        assert_eq!(chunks, [32]);
    }

    #[test]
    #[ignore = "requires GB10 and pinned BARE_QWEN35_MODEL"]
    fn count_route_accepts_prompts_beyond_generation_context() {
        use std::io::{Read, Write};
        use std::net::{TcpListener, TcpStream};

        let dir = std::env::var("BARE_QWEN35_MODEL").unwrap();
        let capacity = 64;
        let backend = Backend::load(
            Path::new(&dir),
            Some(capacity),
            Default::default(),
            &Accelerator::Target,
        )
        .unwrap();
        let messages = [json!({"role":"user","content":" test".repeat(100)})];
        let expected = backend.encode_chat(&messages, 0.).unwrap().len();
        assert!(expected > capacity);
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        std::thread::spawn(move || {
            bare_server::serve_connections(
                listener.incoming().take(4),
                backend,
                ServeConfig::default(),
            )
            .unwrap();
        });
        let post = |path, body: serde_json::Value| {
            let mut socket = TcpStream::connect(addr).unwrap();
            socket
                .set_read_timeout(Some(std::time::Duration::from_secs(10)))
                .unwrap();
            let body = body.to_string();
            write!(
                socket,
                "POST {path} HTTP/1.1\r\nContent-Length: {}\r\n\r\n{body}",
                body.len()
            )
            .unwrap();
            let mut response = String::new();
            socket.read_to_string(&mut response).unwrap();
            response
        };
        let count = "/v1/messages/count_tokens";
        let mut socket = TcpStream::connect(addr).unwrap();
        write!(socket, "GET /telemetry/v1 HTTP/1.1\r\n\r\n").unwrap();
        let mut reply = String::new();
        socket.read_to_string(&mut reply).unwrap();
        let snapshot: serde_json::Value =
            serde_json::from_str(reply.split_once("\r\n\r\n").unwrap().1).unwrap();
        assert_eq!(snapshot["max_seq_len"], capacity);
        let mut body = json!({"model":"fixture","messages":messages,"max_tokens":1});
        let reply = post("/v1/messages", body.clone());
        assert!(
            reply.starts_with("HTTP/1.1 400") && reply.contains("prompt length"),
            "{reply}"
        );
        let reply = post(count, body.clone());
        assert!(reply.starts_with("HTTP/1.1 200"), "{reply}");
        let json: serde_json::Value =
            serde_json::from_str(reply.split_once("\r\n\r\n").unwrap().1).unwrap();
        assert_eq!(json["input_tokens"], expected);
        body["unsupported_option"] = json!(true);
        let reply = post(count, body);
        assert!(
            reply.starts_with("HTTP/1.1 400") && reply.contains("unsupported_option"),
            "{reply}"
        );
    }

    #[test]
    #[ignore = "requires pinned BARE_QWEN35_MODEL tokenizer (CPU only)"]
    fn pinned_text_stream_flushes_utf8_and_stops_in_the_original_field() {
        let tok = BareTokenizer::from_dir(std::env::var("BARE_QWEN35_MODEL").unwrap()).unwrap();
        let render = |ids: &[u32], thinking, stops: &[String]| {
            let (mut reason, mut content) = (String::new(), String::new());
            let mut emit = |ev| {
                match ev {
                    StreamEvent::Reasoning(r) => reason.push_str(&r),
                    StreamEvent::Content(c) => content.push_str(&c),
                    _ => panic!("unexpected stream event"),
                }
                true
            };
            let mut stream = TextStream::new(
                &tok,
                Some((248068, 248069)),
                thinking,
                stops,
                &[],
                &mut emit,
            )
            .unwrap();
            if ids.iter().all(|&id| stream.push(id).unwrap()) {
                stream.finish_field(); // token limit
            }
            let matched_stop = stream.matched_stop.map(str::to_owned);
            (reason, content, matched_stop)
        };
        assert_eq!(tok.decode(&[5513, 28373], false).unwrap(), "� �");
        assert_eq!(tok.decode(&[9008, 104, 254], false).unwrap(), "🫠");
        let mut decoder = tok.byte_level_decoder().unwrap();
        for _ in 0..1024 {
            assert_eq!(decoder.step(5513).unwrap(), "�");
            assert_eq!(decoder.step(28373).unwrap(), " �");
        }
        assert_eq!(decoder.step(9008).unwrap(), "");
        assert_eq!(decoder.step(104).unwrap(), "");
        assert_eq!(decoder.step(254).unwrap(), "🫠");
        assert!(decoder.finish().is_empty());
        for ids in [
            &[5513, 28373][..],
            &[9008, 104, 254],
            &[44, 9008, 104],
            &[187, 94],
        ] {
            let want = tok.decode(ids, false).unwrap();
            for eos in [None, Some(248044), Some(248046)] {
                let mut sequence = ids.to_vec();
                sequence.extend(eos);
                assert_eq!(
                    render(&sequence, false, &[]),
                    (String::new(), want.clone(), None)
                );
            }
        }
        let before = [5513, 44, 9008, 104];
        let after = [254, 28373];
        for (marker, thinking) in [(248069, true), (248068, false)] {
            let ids = [&before[..], &[marker], &after].concat();
            let (r, c, stop) = render(&ids, thinking, &["M�!".into()]);
            let (first, second) = if thinking { (r, c) } else { (c, r) };
            assert_eq!(first, tok.decode(&before, false).unwrap());
            assert_eq!(second, tok.decode(&after, false).unwrap());
            assert_eq!(stop, None);
        }
        // The incomplete code point becomes U+FFFD on flush, completing a
        // withheld stop. Neither the delimiter nor any following field may leak.
        for end in [None, Some(248046), Some(248069)] {
            let mut ids = vec![5513, 44, 9008];
            if let Some(end) = end {
                ids.extend([end, 28373]);
            }
            assert_eq!(
                render(&ids, true, &["M�".into()]),
                ("�".into(), String::new(), Some("M�".into()))
            );
        }
    }

    #[test]
    fn stop_text_holds_partial_matches_across_utf8_deltas() {
        let mut pending = StopText::default();
        let stops = ["é!".into(), "END".into()];
        assert_eq!(pending.push("oneé".into(), &stops), ("one".into(), None));
        assert_eq!(pending.push("x E".into(), &stops), ("éx ".into(), None));
        assert_eq!(
            pending.push("NDextraé!".into(), &stops),
            (String::new(), Some("END"))
        );
    }

    mod checkpoints {
        use super::*;
        use bare_model::{
            prefix_cache::ssd_cache::page_state::{PageBackingState, ScopedPageId},
            qwen35::v2_adapter::{qwen35_compat_spec, Qwen35DraftLayout, Qwen35V2Layout},
        };
        use bare_server::checkpoints::CheckpointTierDto;

        struct TempDir(PathBuf);

        impl TempDir {
            fn new(label: &str) -> Self {
                let name = format!("bare-qwen35-cli-{label}-{}", std::process::id());
                let dir = std::env::temp_dir().join(name);
                let _ = std::fs::remove_dir_all(&dir);
                std::fs::create_dir_all(&dir).unwrap();
                Self(dir)
            }
        }

        impl Drop for TempDir {
            fn drop(&mut self) {
                let _ = std::fs::remove_dir_all(&self.0);
            }
        }

        fn identity() -> Qwen35CompatIdentity {
            Qwen35CompatIdentity {
                exec_mode: ExecModeWire::Exact,
                quant_flags: quant_flags::HAS_DRAFTER,
                sm_arch_code: v2::SM_ARCH_CODE,
                model_fingerprint: [1; 16],
                adapter_fp: [0; 16],
                drafter_fp: [3; 16],
                runtime_build_sha256: runtime_build_sha256(),
            }
        }

        /// A small model with an MTP drafter, or its target alone.
        fn spec(drafted: bool) -> BareCompatSpec {
            let layout = Qwen35V2Layout {
                vocab_size: 11,
                num_full_layers: 2,
                num_linear_layers: 3,
                kv_heads: 2,
                head_dim: 4,
                conv_channels: 5,
                conv_rows: 3,
                ssm_heads: 2,
                ssm_key_dim: 3,
                ssm_value_dim: 4,
                page_size: QWEN35_V2_PAGE_TOKENS,
                drafter: drafted.then_some(Qwen35DraftLayout::Mtp { hidden_bytes: 10, row_bytes: 8 }),
            };
            let identity = if drafted { identity() } else { identity().target_only() };
            qwen35_compat_spec(&layout, &identity).unwrap()
        }

        fn open(dir: &TempDir, drafter: bool) -> Option<Ssd> {
            let cfg = SsdCacheConfig::new(&dir.0, 1 << 30);
            Ssd::open(&cfg, identity(), spec(false), drafter.then(|| spec(true)), 1000).unwrap()
        }

        /// An engine whose pages are functions of its tokens.
        struct Fake {
            compat: BareCompatSpec,
            tokens: Vec<u32>,
            table: PageMetaTable,
            /// Pages copied out so far.
            gathered: std::cell::Cell<usize>,
            scattered: usize,
        }

        impl Fake {
            fn new(ssd: &mut Ssd, drafted: bool, tokens: std::ops::Range<u32>) -> Self {
                let compat = spec(drafted);
                let table = ssd.take_table(compat.clone());
                Self { compat, tokens: tokens.collect(), table, gathered: 0.into(), scattered: 0 }
            }
            fn page(&self, page: usize) -> Vec<u8> {
                let mut bytes = vec![0; self.compat.stored_page_bytes as usize];
                bytes[0] = self.tokens[page * QWEN35_V2_PAGE_TOKENS] as u8;
                bytes
            }
        }

        impl HybridPageSource for Fake {
            fn compat_spec(&self) -> BareCompatSpec {
                self.compat.clone()
            }
            fn committed_tokens(&self) -> &[u32] {
                &self.tokens
            }
            fn full_page_count(&self) -> usize {
                self.tokens.len() / QWEN35_V2_PAGE_TOKENS
            }
            fn tail_kv_tokens(&self) -> u16 {
                (self.tokens.len() % QWEN35_V2_PAGE_TOKENS) as u16
            }
            fn scoped_page_id(&self, page: usize) -> Result<ScopedPageId, String> {
                self.table.current_id(page as u32).map_err(|e| e.to_string())
            }
            fn page_meta_table(&self) -> &PageMetaTable {
                &self.table
            }
            fn page_meta_table_mut(&mut self) -> &mut PageMetaTable {
                &mut self.table
            }
            fn gather_full_page(&self, page: usize, _: ScopedPageId, dst: &mut [u8]) -> Result<(), String> {
                self.gathered.set(self.gathered.get() + 1);
                dst.copy_from_slice(&self.page(page));
                Ok(())
            }
            fn mutable_state_bytes(&self) -> usize {
                5000
            }
            fn gather_mutable_state(&self, dst: &mut [u8]) -> Result<(), String> {
                dst.fill(self.tokens.len() as u8);
                Ok(())
            }
            fn begin_restore(
                &mut self,
                tokens: &[u32],
                pages: usize,
                _: u16,
                _: Option<&SamplerWire>,
            ) -> Result<Vec<ScopedPageId>, String> {
                self.table.reset_all();
                self.tokens = tokens.to_vec();
                (0..pages).map(|page| self.scoped_page_id(page)).collect()
            }
            fn scatter_full_page(&mut self, page: usize, _: ScopedPageId, src: &[u8]) -> Result<(), String> {
                assert_eq!(src, self.page(page));
                self.scattered += 1;
                Ok(())
            }
            fn scatter_mutable_state(&mut self, _: &[u8]) -> Result<(), String> {
                Ok(())
            }
            fn finish_restore(&mut self) -> Result<(), String> {
                Ok(())
            }
            fn abort_and_invalidate(&mut self) {
                self.table.reset_all();
                self.tokens.clear();
            }
        }

        fn spill(ssd: &mut Ssd, source: &mut Fake) {
            assert!(ssd.cache.spill_from(0, source).unwrap());
            assert_eq!(ssd.cache.landed(0, true), Ok(true));
        }

        fn request(tier: CheckpointTierDto, fallback: bool) -> RestoreCheckpointRequest {
            RestoreCheckpointRequest {
                selector: CheckpointSelectorDto::Tag("main".into()),
                min_tier: tier,
                allow_context_fallback: fallback,
            }
        }

        #[test]
        fn identities_follow_the_weights_and_the_drafter() {
            let dir = TempDir::new("identity");
            let write = |name: &str, bytes: &str| std::fs::write(dir.0.join(name), bytes).unwrap();
            write("config.json", "{}");
            write("model.safetensors", "weights");
            let of = |accelerator| compat_identity(&dir.0, &accelerator);
            let target = of(Accelerator::Target).unwrap();
            assert_eq!((target.quant_flags, target.drafter_fp, target.adapter_fp), (0, [0; 16], [0; 16]));
            assert_eq!((target.exec_mode, target.sm_arch_code), (ExecModeWire::Exact, 1210));
            assert_eq!(target.runtime_build_sha256, runtime_build_sha256());
            assert_eq!(of(Accelerator::Target).unwrap(), target);
            // Its pair of models adds no state to a checkpoint.
            assert_eq!(of(Accelerator::SoloSpec("x".into())).unwrap(), target);

            assert!(of(Accelerator::Mtp(3)).is_err(), "there is no MTP head yet");
            write(MTP_FILE, "head");
            let mtp = of(Accelerator::Mtp(3)).unwrap();
            assert_eq!(mtp.quant_flags, quant_flags::HAS_DRAFTER);
            assert_ne!(mtp.drafter_fp, [0; 16]);
            assert_eq!(of(Accelerator::Mtp(1)).unwrap(), mtp);
            let flash = of(Accelerator::Dflash2(dir.0.clone())).unwrap();
            assert_eq!(flash.quant_flags, quant_flags::HAS_DRAFTER);
            assert_ne!(flash.drafter_fp, mtp.drafter_fp);
            // All of them can use the state of the target.
            assert_eq!((mtp.target_only(), flash.target_only()), (target.clone(), target.clone()));

            write("model.safetensors", "other weights");
            assert_ne!(of(Accelerator::Target).unwrap().model_fingerprint, target.model_fingerprint);
        }

        #[test]
        fn turns_are_spilled_once_and_found_after_a_restart() {
            let dir = TempDir::new("lifecycle");
            let mut ssd = open(&dir, false).unwrap();
            let mut turn = Fake::new(&mut ssd, false, 0..130);
            spill(&mut ssd, &mut turn);
            turn.tokens.extend(130..200);
            spill(&mut ssd, &mut turn);
            assert_eq!(turn.gathered.get(), 3, "the first two pages were on disk");
            // Spills are not checkpoints.
            assert_eq!(ssd.cache.list(), Ok(vec![]));

            // Another process would run without the store rather than fail.
            assert!(open(&dir, false).is_none());
            drop(ssd);
            let mut ssd = open(&dir, false).unwrap();
            let prompt: Vec<u32> = (0..300).collect();
            for greedy in [false, true] {
                let hit = ssd.lookup(&prompt, 130, greedy).unwrap();
                assert_eq!((hit.0.matched_tokens, hit.1), (200, false));
                assert!(ssd.lookup(&prompt, 200, greedy).is_none(), "memory already has as much");
                assert!(ssd.lookup(&prompt[..130], 0, greedy).is_none(), "no token left to run");
            }
            let (hit, _) = ssd.lookup(&prompt, 0, true).unwrap();
            let mut target = Fake::new(&mut ssd, false, 0..0);
            ssd.cache.restore_hit_into(&mut target, &hit).unwrap();
            assert_eq!((&target.tokens[..], target.scattered), (&prompt[..200], 3));
            // The restored pages are still on disk, so the next turn adds only its own.
            target.tokens.extend(200..260);
            spill(&mut ssd, &mut target);
            assert_eq!(target.gathered.get(), 1);
        }

        #[test]
        fn greedy_turns_need_the_state_of_their_drafter() {
            let dir = TempDir::new("drafter");
            let mut ssd = open(&dir, true).unwrap();
            let mut turn = Fake::new(&mut ssd, true, 0..130);
            spill(&mut ssd, &mut turn);
            // Tell the table about the finished spill.
            ssd.cache.spill_from(0, &mut turn).unwrap();
            ssd.table = turn.table.clone();
            let backed = |table: &PageMetaTable| {
                table.backing(table.current_id(0).unwrap()).unwrap() != PageBackingState::Unbacked
            };
            assert!(backed(&ssd.table));
            // A sampled reply leaves the drafter behind. Its pages cannot refer to the others.
            let mut sampled = Fake::new(&mut ssd, false, 0..200);
            assert!(!backed(&sampled.table));
            spill(&mut ssd, &mut sampled);
            assert_eq!(sampled.gathered.get(), 3);

            let prompt: Vec<u32> = (0..300).collect();
            let mut found = |known, greedy| {
                ssd.lookup(&prompt, known, greedy).map(|(hit, drafted)| (hit.matched_tokens, drafted))
            };
            assert_eq!(found(0, true), Some((130, true)));
            assert_eq!(found(130, true), None);
            assert_eq!(found(0, false), Some((200, false)));
            assert_eq!(found(130, false), Some((200, false)));
            drop(ssd);
            // Without the drafter, only the state of the target fits.
            let mut ssd = open(&dir, false).unwrap();
            assert_eq!(ssd.lookup(&prompt, 0, true).unwrap().0.matched_tokens, 200);
        }

        #[test]
        fn checkpoints_are_saved_listed_restored_and_unpinned() {
            use CheckpointTierDto::{BitwiseContinuation, ContextOnly, KvRestore};
            let dir = TempDir::new("pinned");
            let mut ssd = open(&dir, true).unwrap();
            let mut turn = Fake::new(&mut ssd, false, 0..150);
            let save = |tag: &str, tier| SaveCheckpointRequest { tag: Some(tag.into()), tier, pin: true };
            let error = ssd.cache.save_from(0, &mut turn, &save("a/b", KvRestore)).unwrap_err();
            assert!(matches!(error, CheckpointError::InvalidTag(_)), "{error}");
            let error = ssd.cache.save_from(0, &mut turn, &save("main", BitwiseContinuation)).unwrap_err();
            assert!(matches!(error, CheckpointError::Incompatible(_)), "no sampler: {error}");
            let saved = ssd.cache.save_from(0, &mut turn, &save("main", KvRestore)).unwrap().checkpoint;
            assert_eq!((saved.tag.as_deref(), saved.tier, saved.committed_tokens), (Some("main"), KvRestore, 150));
            assert_eq!(ssd.cache.list(), Ok(vec![saved.clone()]));

            // Falls through to the state of the target, which is what was saved.
            let mut restore = |req: &RestoreCheckpointRequest| {
                let mut tried = Vec::new();
                let report = restore_attempts(true, req, |drafted, req| {
                    tried.push(drafted);
                    let mut target = Fake::new(&mut ssd, drafted, 0..0);
                    let report = ssd.cache.restore_into(&mut target, req)?;
                    let kv = report.achieved_tier != GuaranteeTier::ContextOnly;
                    assert_eq!(target.tokens.len(), if kv { 150 } else { 0 });
                    Ok(report)
                });
                (report.map(|report| v2::restore_response(&report)), tried)
            };
            for fallback in [false, true] {
                let (response, tried) = restore(&request(KvRestore, fallback));
                let r = response.unwrap();
                assert_eq!((r.id, r.tier, r.restored_tokens, r.reprefill_tokens), (saved.id, KvRestore, 150, 0));
                assert_eq!(tried, [true, false]);
            }
            let r = restore(&request(ContextOnly, false)).0.unwrap();
            assert_eq!((r.tier, r.restored_tokens, r.reprefill_tokens), (ContextOnly, 0, 150));
            let error = restore(&request(BitwiseContinuation, false)).0.unwrap_err();
            assert!(matches!(error, CheckpointError::Incompatible(_)), "{error}");
            let other = CheckpointSelectorDto::Tag("other".into());
            let (missing, tried) = restore(&RestoreCheckpointRequest { selector: other.clone(), ..request(KvRestore, true) });
            assert!(matches!(missing, Err(CheckpointError::NotFound(_))));
            assert_eq!(tried, [true], "only a mismatch is worth another try");

            let main = CheckpointSelectorDto::Tag("main".into());
            let ok = ssd.cache.verify(&main).unwrap();
            assert_eq!((ok.id, ok.valid, ok.pages_checked), (saved.id, true, 2));
            assert!(matches!(ssd.cache.verify(&other), Err(CheckpointError::NotFound(_))));
            ssd.cache.unpin(&main).unwrap();
            assert_eq!(ssd.cache.list(), Ok(vec![]));
        }

        #[test]
        fn saved_tokens_run_again_only_if_they_fit() {
            assert_eq!(check_reprefill(&[1, 9], 2, 10), Ok(()));
            for (tokens, capacity) in [(&[][..], 2), (&[1, 2, 3], 2), (&[1, 10], 2)] {
                let error = check_reprefill(tokens, capacity, 10).unwrap_err();
                assert!(matches!(error, CheckpointError::Incompatible(_)), "{error}");
            }
        }
    }
}
