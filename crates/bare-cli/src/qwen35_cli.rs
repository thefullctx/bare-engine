//! Single-sequence text entry points for the dense hybrid checkpoint.
use std::{
    borrow::Cow,
    path::Path,
    sync::{atomic::AtomicUsize, Arc},
    time::Instant,
};

use crate::xray_tap::Tracer;
use bare_cuda::{CudaContext, CudaDevice};
use bare_model::{
    generate_stream,
    model_engine::generate_prefilled_stream,
    qwen35::{
        is_generation_eos, Qwen35Archive, Qwen35Binding, Qwen35Config, Qwen35Engine, PREFILL_CHUNK,
    },
    tokenizer::{ByteLevelDecoder, Qwen35ChatTemplate},
    xray::Tap,
    BareModelEngine, BareTokenizer, GenOutput, Qwen4StreamEvent, Qwen4StreamParser, SamplingParams,
};
use bare_runtime::mem_guard::{MemoryGuard, MemoryGuardConfig};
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
                | "--ssd-cache-dir"
                | "--ssd-cache-gb"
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
    }

    pub fn check(&self) -> Result<(), String> {
        if let Some(flag) = self
            .unsupported
            .as_deref()
            .or(self.draft_steps.then_some("--draft-steps"))
            .or(self.system.then_some("--system"))
        {
            return Err(format!(
                "qwen3_5 target-only text inference does not support {flag}"
            ));
        }
        Ok(())
    }

    pub fn check_muse(&self, use_spec: bool) -> Result<(), String> {
        if self.draft_steps && !use_spec {
            return Err("Muse Glimmer --draft-steps requires --drafter <assistant_dir>".into());
        }
        if let Some(flag) = &self.unsupported {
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

struct Backend {
    engine: Qwen35Engine,
    tokenizer: Arc<BareTokenizer>,
    template: Arc<Qwen35ChatTemplate>,
    think_start: u32,
    think_end: u32,
    model_id: String,
    tap: Tap,
}

impl Backend {
    fn load(
        dir: &Path,
        context: Option<usize>,
        mem: MemoryGuardConfig,
        accelerator: &Accelerator,
    ) -> Result<Self, String> {
        Self::load_with_slots(dir, context, mem, accelerator, None)
    }

    fn load_with_slots(
        dir: &Path,
        context: Option<usize>,
        mem: MemoryGuardConfig,
        accelerator: &Accelerator,
        prefix_slots: Option<usize>,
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
        Ok(Self {
            engine,
            tokenizer: Arc::new(tokenizer),
            template: Arc::new(template),
            think_start,
            think_end,
            model_id: dir.display().to_string(),
            tap: Tap::default(),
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
        let cached_tokens = self
            .engine
            .begin_request(ids, output.sampling.is_greedy())?;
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
            output.sampling,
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
            ..Default::default()
        };
        if connected && !cancelled() {
            self.engine.finish_request(ids, &gen.token_ids)?;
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
            self.engine.reset_caches()?;
            return Err("qwen3_5 finished without the requested tool call".into());
        }
        Ok(stats)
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
    let mut backend = Backend::load_with_slots(dir, context, mem, accelerator, Some(0))?;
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
    let mut backend = Backend::load_with_slots(dir, context, mem, accelerator, Some(0))?;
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
) -> Result<(Box<dyn InferenceBackend>, usize), String> {
    let mut backend = Backend::load(dir, context, mem, accelerator)?;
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
    let mut backend = Backend::load_with_slots(
        dir,
        opts.max_seq_len,
        opts.mem_cfg,
        accelerator,
        prefix_slots,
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
}
