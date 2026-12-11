use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, ExitCode};
use std::sync::Arc;
use std::num::NonZeroUsize;
use std::time::{Duration, Instant};

use bare_cuda::{CudaContext, CudaDevice, DeviceBuffer};
use bare_model::prefix_cache::{ssd_cache, ssd_cache::SsdCacheConfig, SSD_LIMIT_FILE};
use bare_model::structured::{Schema, StructuredEvent, StructuredSampler, TokenVocabulary};
use bare_model::AdapterFingerprint;
use bare_model::tokenizer::{
    history_before_last_input, render_chat_history, strict_token_prefix, TOK_CONTENT_TEXT,
    TOK_CONTENT_THINKING, TOK_END_MESSAGE, TOK_END_SAMPLING, TOK_MSG_MODEL,
};
use bare_model::{
    find_stop_suffix, format_chat_prompt, generate_speculative_sampled_stream,
    generate_speculative_structured_stream, generate_speculative_with_lookup_history,
    image_placeholder_token_id, is_qwen4_dir, load_image_source, parse_reasoning_effort_str,
    reject_multimodal_inputs, render_chat_prompt, BareModelEngine, BareTokenizer, DFlash2Engine,
    DraftShortlist, DsparkEngine, DsparkWeights, GenOutput, InklingBatchEngine, InklingEngine,
    InklingModelConfig, InklingStreamParser, InklingTextWeights, ModelKind, ParsedDelta,
    PrefixCache, QuantConfig, Qwen4Config, Qwen4DrafterInspect, Qwen4Inspect, SafetensorsArchive,
    SamplingParams, ShardConfig, SpecDrafter, VisionEngine, DEFAULT_POOL_TOKENS, DRAFT_STEPS_AUTO,
    MAX_LANES, MAX_PREFILL_B,
};
use bare_runtime::comm::NoopCommunicator;
use bare_runtime::diag::run_system_diag;
use bare_runtime::mem_guard::{MemoryGuard, MemoryGuardConfig, GIB, MIB};
use bare_server::{
    serve_http_with_config, BatchInferenceBackend, BatchRequest, GenerateParams, GenerateStats,
    InferenceBackend, ResponseFormat, ServeConfig, StreamEvent,
};

mod chat_cli;
mod qwen4_cli;
mod qwen_cli;

const VERSION: &str = env!("CARGO_PKG_VERSION");

fn print_help() {
    println!(
        "bare {VERSION} — Blackwell Accelerated Runtime Engine (GB10)\n\n\
USAGE:\n    bare <COMMAND> [OPTIONS]\n\n\
COMMANDS:\n    diag     Run GB10 CUDA Driver, unified memory, and Anti-Zombie budget diagnostics\n    inspect  Zero-copy mmap and validate model + drafter + tokenizer\n    run      Run single-prompt CLI inference\n    bench    Run prefill and decode throughput benchmark\n    serve    Start OpenAI- and Anthropic-compatible HTTP/SSE server\n    chat     Chat with a running server or use bare chat <model> locally\n    cache    Inspect, prune or clear NVMe SSD prefix cache files\n\nKEY SERVE OPTIONS:\n    --drafter <dflash2|dspark|path>   Speculative drafter\n    --fp8-dense                       FP8 dense projections / LM head\n    --shortlist-len <N>               DFlash2 lossless draft shortlist rows (default: 65536 Qwen4, 131072 Inkling)\n    --no-shortlist                    Disable the automatic DFlash2 draft shortlist\n    --batch-lanes <1..=8>             Multi-lane continuous batching (262K paged KV pool)\n    --ssd-cache-dir <path>            Zero-copy O_DIRECT NVMe prefix cache tier\n    --ssd-cache-gb <float>            SSD cache disk cap (default 32.0 GiB)\n\n\
DIAG OPTIONS:\n    --max-mem-gb <N>      Simulate or cap total unified memory in GiB (e.g. 64)\n    --os-reserve-gb <N>   Override OS safety buffer in GiB (default: 8 for <=72G, 12 otherwise)\n    -h, --help            Print help\n    -V, --version         Print version"
    );
}

fn parse_u64_flag(args: &[String], idx: &mut usize, flag: &str) -> Result<u64, String> {
    let next = args
        .get(*idx + 1)
        .ok_or_else(|| format!("missing value for {flag}"))?;
    *idx += 1;
    next.parse::<u64>()
        .map_err(|_| format!("invalid integer for {flag}: {next}"))
}

/// Parses `--draft-steps <auto|1..=7>`; `auto` maps to `DRAFT_STEPS_AUTO`.
fn parse_draft_steps_flag(args: &[String], idx: &mut usize) -> Result<usize, String> {
    let next = args
        .get(*idx + 1)
        .ok_or_else(|| String::from("missing value for --draft-steps"))?;
    *idx += 1;
    if next.eq_ignore_ascii_case("auto") {
        return Ok(DRAFT_STEPS_AUTO);
    }
    match next.parse::<usize>() {
        Ok(k) if (1..=7).contains(&k) => Ok(k),
        _ => Err(format!("--draft-steps must be auto or 1..=7, got {next}")),
    }
}

/// FNV-1a over little-endian token ids, for quick greedy-parity checks across runs.
fn fnv1a_tokens(ids: &[u32]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for id in ids {
        for b in id.to_le_bytes() {
            h ^= b as u64;
            h = h.wrapping_mul(0x0100_0000_01b3);
        }
    }
    h
}

/// Parses `--prefill-chunk <1..=MAX_PREFILL_B>` (tokens per prefill forward pass).
fn parse_prefill_chunk_flag(args: &[String], idx: &mut usize) -> Result<usize, String> {
    let n = parse_u64_flag(args, idx, "--prefill-chunk")? as usize;
    if !(1..=MAX_PREFILL_B).contains(&n) {
        return Err(format!(
            "--prefill-chunk must be 1..={MAX_PREFILL_B}, got {n}"
        ));
    }
    Ok(n)
}

/// Qwen3-MoE has no DSpark draft model: speculative flags are ignored.
#[derive(Clone, Debug)]
enum DrafterChoice {
    Dspark,
    Dflash2(Option<PathBuf>),
}

fn parse_drafter_flag(args: &[String], idx: &mut usize) -> Result<DrafterChoice, String> {
    let v = parse_str_flag(args, idx, "--drafter")?;
    match v.as_str() {
        "dspark" => Ok(DrafterChoice::Dspark),
        "dflash2" => Ok(DrafterChoice::Dflash2(None)),
        other => Ok(DrafterChoice::Dflash2(Some(PathBuf::from(other)))),
    }
}

const DEFAULT_INKLING_SHORTLIST_LEN: usize = 131_072;

/// Shortlist flags shared by `run`, `bench`, `chat` and `serve`.
/// When `--shortlist-len` is omitted, Qwen4 defaults to 65,536 and Inkling defaults
/// to 131,072 (stripping ~69K rare-ideograph/unused rows with 0% acceptance loss).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct ShortlistFlags {
    len: Option<usize>,
    disabled: bool,
}

impl ShortlistFlags {
    fn for_qwen4(self) -> usize {
        self.len.unwrap_or(qwen4_cli::DEFAULT_SHORTLIST_LEN)
    }

    fn for_inkling(self) -> usize {
        self.len.unwrap_or(DEFAULT_INKLING_SHORTLIST_LEN)
    }

    fn parse_flag(&mut self, args: &[String], i: &mut usize) -> Result<bool, String> {
        match args[*i].as_str() {
            "--shortlist-len" => {
                self.len = Some(parse_u64_flag(args, i, "--shortlist-len")? as usize)
            }
            "--no-shortlist" => self.disabled = true,
            _ => return Ok(false),
        }
        Ok(true)
    }
}

/// `--warmup` / `--iters` are benchmark-only; parsed in one place so they can
/// be unit-tested without loading a model.
fn parse_bench_timing_flag(
    args: &[String],
    i: &mut usize,
    warmup: &mut usize,
    iters: &mut usize,
) -> Result<bool, String> {
    match args[*i].as_str() {
        "--warmup" => *warmup = parse_u64_flag(args, i, "--warmup")? as usize,
        "--iters" => *iters = parse_u64_flag(args, i, "--iters")? as usize,
        _ => return Ok(false),
    }
    Ok(true)
}

fn resolve_dflash2_dir(explicit: Option<&Path>) -> Result<PathBuf, String> {
    if let Some(p) = explicit {
        if p.join("config.json").is_file() && p.join("model.safetensors").is_file() {
            return Ok(p.to_path_buf());
        }
        return Err(format!(
            "DFlash2 model directory {} missing config.json or model.safetensors",
            p.display()
        ));
    }
    let home = env::var("HOME").map_err(|_| String::from("HOME not set"))?;
    let snapshots = PathBuf::from(home)
        .join(".cache/huggingface/hub/models--incoai--Inkling-2-Mini-DFlash2/snapshots");
    if let Ok(entries) = fs::read_dir(&snapshots) {
        for entry in entries.flatten() {
            let p = entry.path();
            if p.join("config.json").is_file() && p.join("model.safetensors").is_file() {
                return Ok(p);
            }
        }
    }
    Err(format!(
        "DFlash2 checkpoint not found in {} (pass --drafter <path>)",
        snapshots.display()
    ))
}

#[allow(clippy::too_many_arguments)] // target, config, guard and the shortlist policy are all load inputs
fn load_drafter(
    choice: &DrafterChoice,
    target_dir: &Path,
    cfg: &InklingModelConfig,
    engine: &InklingEngine,
    guard: &MemoryGuard,
    max_seq_len: usize,
    shortlist_len: usize,
    no_shortlist: bool,
) -> Result<SpecDrafter, String> {
    match choice {
        DrafterChoice::Dspark => {
            let mtp_st = SafetensorsArchive::open(target_dir.join("mtp.safetensors"))?;
            let dspark_w =
                DsparkWeights::bind(&mtp_st, &cfg.mtp_config, cfg.text_config.vocab_size)?;
            let ds = DsparkEngine::load(&mtp_st, &dspark_w, engine, guard, max_seq_len)?;
            Ok(SpecDrafter::Dspark(Box::new(ds)))
        }
        DrafterChoice::Dflash2(explicit) => {
            let d2_dir = resolve_dflash2_dir(explicit.as_deref())?;
            let d2 = DFlash2Engine::load(&d2_dir, engine, guard, max_seq_len)?;
            let mut drafter = SpecDrafter::Dflash2(Box::new(d2));
            let vocab = cfg.text_config.unpadded_vocab_size;
            if !no_shortlist
                && shortlist_len > 0
                && shortlist_len < vocab
                && target_dir.join("tokenizer.json").is_file()
            {
                let sl = DraftShortlist::for_inkling(target_dir, shortlist_len)?;
                drafter.attach_shortlist(engine, &sl)?;
                eprintln!(
                    "DFlash2 shortlist active: {} / {} tokens",
                    sl.token_ids().len(),
                    vocab
                );
            }
            Ok(drafter)
        }
    }
}

fn qwen4_cli_opts(
    fp8_dense: bool,
    use_spec: bool,
    drafter_choice: &DrafterChoice,
    max_seq_len: Option<usize>,
    lanes: usize,
    mem_cfg: &MemoryGuardConfig,
    reasoning_effort: Option<String>,
) -> qwen4_cli::Qwen4CliOptions {
    let drafter = match drafter_choice {
        DrafterChoice::Dflash2(Some(path)) => Some(path.clone()),
        _ => None,
    };
    qwen4_cli::Qwen4CliOptions {
        fp8_dense,
        use_spec,
        drafter,
        max_seq_len,
        lanes,
        max_mem_gb: mem_cfg.max_mem_bytes.map(|bytes| bytes / GIB),
        os_reserve_gb: mem_cfg.os_reserve_bytes.map(|bytes| bytes / GIB),
        reasoning_effort,
        ..qwen4_cli::Qwen4CliOptions::new()
    }
}

/// Wave 2 removed the Wave 1 single-lane clamp: concurrent requests may carry
/// different LoRA adapters and are admitted into separate paged lanes.
fn resolve_serve_batch_lanes(_lora_adapters: usize, requested: usize) -> usize {
    requested
}

/// Resolves and prints the header-only summary used by `bare inspect --lora ...`.
fn print_lora_inspect(flags: &qwen4_cli::LoraFlags) -> Result<(), String> {
    let cfg = qwen4_cli::LoraCliConfig::build(flags, false)?;
    if cfg.infos.is_empty() {
        return Ok(());
    }
    println!("=== LoRA Adapters ===");
    for info in &cfg.infos {
        // Header-only routed-expert detection: PEFT / Tinker expert tensors carry
        // `.mlp.experts.` (or a fused `gate_up_proj`) in their names.
        let routed_expert = SafetensorsArchive::open(info.dir.join("adapter_model.safetensors"))
            .ok()
            .is_some_and(|archive| {
                archive.names().any(|name| {
                    name.contains(".mlp.experts.") || name.contains("experts.") && name.contains("lora_")
                })
            });
        println!(
            "{}  path={}  r={} alpha={:.2} rslora={} scale={:.2} modules={} experts={} gpu={:.2} MiB  fp={}",
            info.name,
            info.dir.display(),
            info.rank,
            info.alpha,
            info.use_rslora,
            info.user_scale,
            info.num_modules,
            if routed_expert { "routed+dense" } else { "dense" },
            info.gpu_bytes as f64 / (1 << 20) as f64,
            qwen4_cli::adapter_hex(&info.fingerprint),
        );
    }
    Ok(())
}

/// Applies the shared Wave 1 LoRA contract to the single-lane Inkling engine.
fn activate_inkling_lora(
    engine: &mut InklingEngine,
    cfg: &qwen4_cli::LoraCliConfig,
    name: Option<&str>,
    scope_cache: impl FnMut(AdapterFingerprint, Option<&str>),
) -> Result<AdapterFingerprint, String> {
    qwen4_cli::activate_lora(engine, cfg, name, scope_cache)
}

fn warn_no_spec(use_spec: bool, draft_steps: usize) {
    if use_spec || draft_steps != DRAFT_STEPS_AUTO {
        eprintln!("note: --spec / --draft-steps apply to Inkling's DSpark drafter; qwen3_moe decodes without speculation");
    }
}

fn format_draft_steps(k: usize) -> String {
    if k == DRAFT_STEPS_AUTO {
        String::from("auto")
    } else {
        k.to_string()
    }
}

fn parse_str_flag(args: &[String], idx: &mut usize, flag: &str) -> Result<String, String> {
    let next = args
        .get(*idx + 1)
        .ok_or_else(|| format!("missing value for {flag}"))?;
    *idx += 1;
    Ok(next.clone())
}

fn parse_f32_flag(args: &[String], idx: &mut usize, flag: &str) -> Result<f32, String> {
    let next = args
        .get(*idx + 1)
        .ok_or_else(|| format!("missing value for {flag}"))?;
    *idx += 1;
    next.parse::<f32>()
        .map_err(|_| format!("invalid float for {flag}: {next}"))
}

fn home_dir() -> PathBuf {
    env::var_os("HOME")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("."))
}

/// Shard files listed in `model.safetensors.index.json`.
fn index_shards(dir: &Path) -> Option<Vec<String>> {
    let text = fs::read_to_string(dir.join("model.safetensors.index.json")).ok()?;
    let v: serde_json::Value = serde_json::from_str(&text).ok()?;
    let mut shards: Vec<String> = v
        .get("weight_map")?
        .as_object()?
        .values()
        .filter_map(|f| f.as_str().map(String::from))
        .collect();
    shards.sort();
    shards.dedup();
    Some(shards)
}

fn has_required_files(dir: &Path, need_spec: bool) -> bool {
    if !dir.join("config.json").is_file() || !dir.join("hf_quant_config.json").is_file() {
        return false;
    }
    let has_tokenizer = dir.join("tokenizer.json").is_file()
        || dir.join("tiktoken.model").is_file()
        || dir.join("tokenizer-compat/tokenizer.json").is_file();
    if !has_tokenizer {
        return false;
    }
    match ModelKind::detect(dir) {
        Ok(ModelKind::Qwen3Moe | ModelKind::Qwen4Moe) => index_shards(dir)
            .is_some_and(|s| !s.is_empty() && s.iter().all(|f| dir.join(f).is_file())),
        _ => {
            dir.join("model-00001-of-00001.safetensors").is_file()
                && (!need_spec || dir.join("mtp.safetensors").is_file())
        }
    }
}

fn download_hf_file(spec: &str, dir: &Path, fname: &str) -> Result<(), String> {
    let dst = dir.join(fname);
    if dst.is_file() {
        return Ok(());
    }
    let part = dir.join(format!("{fname}.part"));
    let url = format!("https://huggingface.co/{spec}/resolve/main/{fname}");
    eprintln!("Downloading {spec}/{fname} -> {}", dst.display());
    let mut cmd = Command::new("curl");
    cmd.arg("-fL")
        .arg("--progress-bar")
        .arg("--retry")
        .arg("5")
        .arg("--retry-all-errors")
        .arg("--retry-delay")
        .arg("2")
        .arg("-C")
        .arg("-")
        .arg("-o")
        .arg(&part);
    if let Some(tok) = env::var("HF_TOKEN").ok().filter(|s| !s.is_empty()) {
        cmd.arg("-H").arg(format!("Authorization: Bearer {tok}"));
    }
    cmd.arg(&url);
    let status = cmd
        .status()
        .map_err(|e| format!("failed to invoke curl for {url}: {e}"))?;
    if !status.success() {
        return Err(format!("curl download failed for {url} (exit {status})"));
    }
    fs::rename(&part, &dst).map_err(|e| format!("failed to finalize {}: {e}", dst.display()))
}

fn resolve_model_dir(spec: &str, need_spec: bool) -> Result<PathBuf, String> {
    let p = Path::new(spec);
    if p.is_dir() {
        return Ok(p.to_path_buf());
    }
    let looks_like_hf_repo =
        !spec.starts_with('/') && !spec.starts_with('.') && spec.matches('/').count() == 1;
    if !looks_like_hf_repo {
        return Err(format!("model directory not found: {spec}"));
    }

    let slug = spec.replace('/', "--");
    let bare_dir = home_dir().join(".cache/bare/models").join(&slug);
    if has_required_files(&bare_dir, need_spec) {
        return Ok(bare_dir);
    }

    let hf_snaps = home_dir()
        .join(".cache/huggingface/hub")
        .join(format!("models--{slug}"))
        .join("snapshots");
    if let Ok(entries) = fs::read_dir(&hf_snaps) {
        for entry in entries.flatten() {
            let snap = entry.path();
            if snap.is_dir() && has_required_files(&snap, need_spec) {
                return Ok(snap);
            }
        }
    }

    fs::create_dir_all(&bare_dir)
        .map_err(|e| format!("failed to create {}: {e}", bare_dir.display()))?;
    // config.json first: the model type decides which files the checkpoint has.
    download_hf_file(spec, &bare_dir, "config.json")?;
    let kind = ModelKind::detect(&bare_dir)?;
    let mut files: Vec<String> = vec![String::from("hf_quant_config.json")];
    match kind {
        ModelKind::Qwen4Moe => {
            files.push(String::from("tiktoken.model"));
            files.push(String::from("tokenizer_config.json"));
            download_hf_file(spec, &bare_dir, "model.safetensors.index.json")?;
            files.extend(
                index_shards(&bare_dir)
                    .ok_or_else(|| String::from("model.safetensors.index.json has no shards"))?,
            );
        }
        ModelKind::Qwen3Moe => {
            files.push(String::from("tokenizer.json"));
            files.push(String::from("tokenizer_config.json"));
            download_hf_file(spec, &bare_dir, "model.safetensors.index.json")?;
            files.extend(
                index_shards(&bare_dir)
                    .ok_or_else(|| String::from("model.safetensors.index.json has no shards"))?,
            );
        }
        ModelKind::Inkling => {
            files.push(String::from("tokenizer.json"));
            files.push(String::from("model-00001-of-00001.safetensors"));
            if need_spec {
                files.push(String::from("mtp.safetensors"));
            }
        }
    }
    for f in &files {
        download_hf_file(spec, &bare_dir, f)?;
    }
    Ok(bare_dir)
}

fn resolve_max_seq_len(
    explicit: Option<usize>,
    guard: &MemoryGuard,
    weights_bytes: u64,
    use_spec: bool,
) -> Result<usize, String> {
    resolve_max_seq_len_for_copies(explicit, guard, weights_bytes, use_spec, 1)
}

fn resolve_max_seq_len_for_copies(
    explicit: Option<usize>,
    guard: &MemoryGuard,
    weights_bytes: u64,
    use_spec: bool,
    kv_copies: usize,
) -> Result<usize, String> {
    if let Some(n) = explicit {
        return Ok(n);
    }
    let budget = guard
        .compute_budget(weights_bytes)
        .map_err(|e| e.to_string())?;
    Ok(MemoryGuard::recommend_max_seq_len_for_copies(
        &budget, use_spec, kv_copies,
    ))
}

fn run_diag(args: &[String]) -> Result<(), String> {
    let mut cfg = MemoryGuardConfig::default();
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--max-mem-gb" => {
                let gb = parse_u64_flag(args, &mut i, "--max-mem-gb")?;
                cfg.max_mem_bytes = Some(gb.saturating_mul(GIB));
            }
            "--os-reserve-gb" => {
                let gb = parse_u64_flag(args, &mut i, "--os-reserve-gb")?;
                cfg.os_reserve_bytes = Some(gb.saturating_mul(GIB));
            }
            "-h" | "--help" => {
                print_help();
                return Ok(());
            }
            other => return Err(format!("unknown option for `bare diag`: {other}")),
        }
        i += 1;
    }

    let report = run_system_diag(cfg)?;
    print!("{report}");
    Ok(())
}

fn run_inspect(args: &[String]) -> Result<(), String> {
    let mut model_dir: Option<PathBuf> = None;
    let mut mem_cfg = MemoryGuardConfig::default();
    let mut drafter: Option<PathBuf> = None;
    let mut fp8_dense = false;
    let mut lora_flags = qwen4_cli::LoraFlags::default();
    let mut i = 0;
    while i < args.len() {
        if lora_flags.parse_flag(args, &mut i)? {
            i += 1;
            continue;
        }
        match args[i].as_str() {
            "--max-mem-gb" => {
                let gb = parse_u64_flag(args, &mut i, "--max-mem-gb")?;
                mem_cfg.max_mem_bytes = Some(gb.saturating_mul(GIB));
            }
            "--drafter" => {
                drafter = Some(PathBuf::from(parse_str_flag(args, &mut i, "--drafter")?))
            }
            "--fp8-dense" => fp8_dense = true,
            "-h" | "--help" => {
                println!(
                    "USAGE: bare inspect <model_dir> [--drafter <dflash2_dir>] [--fp8-dense] [--max-mem-gb <N>] [--lora <[name=]path>] [--default-lora <name>] [--lora-scale <f32>] [--lora-merge]"
                );
                return Ok(());
            }
            other if !other.starts_with('-') && model_dir.is_none() => {
                model_dir = Some(PathBuf::from(other));
            }
            other => return Err(format!("unexpected argument for `bare inspect`: {other}")),
        }
        i += 1;
    }

    let model_spec =
        model_dir.ok_or_else(|| String::from("usage: bare inspect <model_dir_or_hf_repo>"))?;
    let dir = resolve_model_dir(&model_spec.to_string_lossy(), true)?;
    if !lora_flags.specs.is_empty() {
        print_lora_inspect(&lora_flags)?;
    }
    if Qwen4Config::is_qwen4_dir(&dir) {
        return run_inspect_qwen4(&dir, &mem_cfg, drafter.as_deref(), fp8_dense);
    }
    if drafter.is_some() || fp8_dense {
        return Err(String::from(
            "--drafter/--fp8-dense apply to Qwen4 checkpoints; use --spec for Inkling",
        ));
    }
    let t0 = Instant::now();

    let cfg = InklingModelConfig::from_file(dir.join("config.json"))?;
    let quant = QuantConfig::from_file(dir.join("hf_quant_config.json"))?;

    let main_st = SafetensorsArchive::open(dir.join("model-00001-of-00001.safetensors"))?;
    let mtp_st = SafetensorsArchive::open(dir.join("mtp.safetensors"))?;

    let text_weights = InklingTextWeights::bind(&main_st, &cfg, &quant, ShardConfig::default())?;
    let dspark_weights = DsparkWeights::bind(&mtp_st, &cfg.mtp_config, cfg.text_config.vocab_size)?;

    let tokenizer = BareTokenizer::from_dir(&dir)?;
    let sample = "Hello, DGX Spark!";
    let ids = tokenizer.encode(sample, false)?;
    let decoded = tokenizer.decode(&ids, true)?;
    if decoded != sample {
        return Err(format!(
            "tokenizer round-trip mismatch: '{sample}' -> {ids:?} -> '{decoded}'"
        ));
    }

    let total_weights_bytes = (text_weights.total_bytes + dspark_weights.total_bytes) as u64;
    let guard = MemoryGuard::new(mem_cfg);
    let budget = guard
        .compute_budget(total_weights_bytes)
        .map_err(|e| e.to_string())?;

    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;

    println!("=== BARE Model Inspect ===");
    println!("Model dir     : {}", dir.display());
    println!(
        "Architecture  : {} physical layers -> {} effective passes (loop {}..{} x{})",
        cfg.text_config.num_hidden_layers,
        cfg.text_config.effective_num_layers(),
        cfg.text_config.loop_config.core_start,
        cfg.text_config.loop_config.core_end,
        cfg.text_config.loop_config.num_passes
    );
    println!(
        "Main Weights  : {} bound tensors ({:.2} GiB) from {} total archive tensors",
        text_weights.tensor_count,
        text_weights.total_bytes as f64 / GIB as f64,
        main_st.len()
    );
    println!(
        "DSpark Weights: {} bound tensors ({:.2} MiB) from {} total archive tensors",
        dspark_weights.tensor_count,
        dspark_weights.total_bytes as f64 / MIB as f64,
        mtp_st.len()
    );
    println!(
        "Tokenizer     : vocab={} | round-trip PASS ({} tokens)",
        tokenizer.vocab_size(),
        ids.len()
    );
    println!(
        "Anti-Zombie   : profile={} | weights={:.2} GiB | max_kv_arena={:.2} GiB",
        budget.profile,
        budget.weights_bytes as f64 / GIB as f64,
        budget.kv_arena_bytes as f64 / GIB as f64
    );
    println!("Cold-Load Time: {:.1} ms", elapsed_ms);
    Ok(())
}

fn with_commas(n: usize) -> String {
    let digits = n.to_string();
    let mut out = String::with_capacity(digits.len() + digits.len() / 3);
    for (i, ch) in digits.chars().enumerate() {
        if i > 0 && (digits.len() - i).is_multiple_of(3) {
            out.push(',');
        }
        out.push(ch);
    }
    out
}

fn qwen4_budget_row(
    label: &str,
    total_bytes: u64,
    weights_bytes: u64,
    drafter_bytes: u64,
) -> String {
    let os_reserve = if total_bytes <= 72 * GIB {
        8 * GIB
    } else {
        12 * GIB
    };
    let b = MemoryGuard::qwen4_budget(total_bytes, os_reserve, weights_bytes, drafter_bytes, 1);
    format!(
        "{label:<14}: max {} tokens | state {:.2} GiB @ max | ceiling {:.2} GiB (os reserve {:.0} GiB)",
        with_commas(b.max_context_tokens),
        round2(b.state_bytes_at(b.max_context_tokens) as f64 / GIB as f64),
        (b.total_bytes - b.os_reserve_bytes) as f64 / GIB as f64,
        b.os_reserve_bytes as f64 / GIB as f64,
    )
}

/// Round half away from zero (Rust's `{:.2}` rounds half to even, so 20.625 would print
/// as 20.62; operators expect 20.63).
fn round2(x: f64) -> f64 {
    (x * 100.0).round() / 100.0
}

fn run_inspect_qwen4(
    dir: &Path,
    mem_cfg: &MemoryGuardConfig,
    drafter: Option<&Path>,
    fp8_dense: bool,
) -> Result<(), String> {
    let t0 = Instant::now();
    let inspect = Qwen4Inspect::from_dir(dir)?;
    let cfg = &inspect.config;
    let drafter_dir = match drafter {
        Some(p) => Some(p.to_path_buf()),
        None => {
            let candidate = dir.join("Dflash2");
            candidate.join("config.json").is_file().then_some(candidate)
        }
    };
    let drafter_inspect = drafter_dir
        .as_deref()
        .map(Qwen4DrafterInspect::from_dir)
        .transpose()?;

    let full = cfg.full_attention_layers();
    let full_list = full
        .iter()
        .map(|i| i.to_string())
        .collect::<Vec<_>>()
        .join(", ");
    let eos = cfg
        .eos_token_ids
        .iter()
        .map(|t| t.to_string())
        .collect::<Vec<_>>()
        .join(", ");
    let fc = drafter_inspect
        .as_ref()
        .map(|d| format!("{:?}", d.fc_shape))
        .unwrap_or_else(|| String::from("n/a"));

    println!("=== BARE Qwen4 Inspect ===");
    println!("Model dir     : {}", dir.display());
    println!(
        "Architecture  : {} ({}) | {} layers | {} linear_attention + {} full_attention",
        cfg.model_type,
        cfg.text_model_type,
        cfg.num_hidden_layers,
        cfg.linear_attention_layers().len(),
        full.len()
    );
    println!("QSA layers    : {full_list}");
    println!(
        "Hyper-conn    : {} streams, lowrank {} | final hyper_connection_mixer present",
        cfg.hc_count, cfg.hc_lowrank
    );
    println!(
        "PLE           : layer_ids {:?} (1-indexed) -> {} layer(s) | {} FP8 shards [{}, {}]",
        cfg.ple_layer_ids,
        cfg.ple_layers_zero_based().len(),
        cfg.split_ngram_parts,
        qwen4_config_shard_rows(),
        cfg.hidden_size / 16
    );
    println!(
        "MoE           : {} experts, top-{} | intermediate {} | shared_expert BF16 + gate [1, {}]",
        cfg.num_experts, cfg.num_experts_per_tok, cfg.moe_intermediate_size, cfg.hidden_size
    );
    println!(
        "Experts       : {} tensors | {} bytes ({:.3} GiB)",
        inspect.experts.tensors,
        inspect.experts.bytes,
        inspect.experts.bytes as f64 / GIB as f64
    );
    println!(
        "PLE shards    : {} tensors | {} bytes ({:.3} GiB)",
        inspect.ple_shards.tensors,
        inspect.ple_shards.bytes,
        inspect.ple_shards.bytes as f64 / GIB as f64
    );
    println!(
        "Dense weights : {} tensors | {} bytes ({:.3} GiB)",
        inspect.dense.tensors,
        inspect.dense.bytes,
        inspect.dense.bytes as f64 / GIB as f64
    );
    println!(
        "Text payload  : {} bytes ({:.3} GiB)",
        inspect.text_payload_bytes(),
        inspect.text_payload_bytes() as f64 / GIB as f64
    );
    println!(
        "Skipped vision: {} tensors | {} bytes ({:.3} GiB)",
        inspect.vision.tensors,
        inspect.vision.bytes,
        inspect.vision.bytes as f64 / GIB as f64
    );
    println!(
        "Skipped MTP   : {} tensors | {} bytes ({:.3} GiB)",
        inspect.mtp.tensors,
        inspect.mtp.bytes,
        inspect.mtp.bytes as f64 / GIB as f64
    );
    println!(
        "Payload total : {} bytes ({:.3} GiB) across {} shards",
        inspect.total_payload_bytes,
        inspect.total_payload_bytes as f64 / GIB as f64,
        inspect.shards
    );
    println!(
        "Quantization  : {} | NVFP4 group_size 16 x{} experts | FP8 PLE",
        cfg.quant_algo, cfg.nvfp4_expert_layers
    );
    println!("EOS tokens    : [{eos}]");
    println!(
        "Text-only     : vision/video requests rejected with \"{}\"",
        bare_model::qwen4_config::MULTIMODAL_REJECT_MESSAGE
    );

    if let Some(d) = drafter_inspect.as_ref() {
        println!();
        println!("=== DFlash2 Drafter ===");
        println!(
            "Dir           : {}",
            drafter_dir
                .as_ref()
                .map(|p| p.display().to_string())
                .unwrap_or_default()
        );
        println!(
            "Tensors       : {} ({}) | {} bytes ({:.3} GiB)",
            d.tensor_count,
            d.dtype.as_deref().unwrap_or("unknown"),
            d.payload_bytes,
            d.payload_bytes as f64 / GIB as f64
        );
        println!("Taps          : target_layer_ids={:?}", d.target_layer_ids);
        println!(
            "Block/Mask    : block_size={} mask_token_id={} sliding_window={}",
            d.block_size, d.mask_token_id, d.sliding_window
        );
        println!(
            "Selector      : rank={} top_k={} final_logit_softcapping={:?}",
            d.selector_rank, d.selector_top_k, d.final_logit_softcapping
        );
        println!(
            "Shapes        : fc.weight={fc} | {} layers x {} heads / {} kv heads x {} dim",
            d.num_hidden_layers, d.num_attention_heads, d.num_key_value_heads, d.head_dim
        );
    }

    let weights_bytes = if fp8_dense {
        MemoryGuard::qwen4_active_text_weights_bytes(true)
    } else {
        inspect.text_payload_bytes()
    };
    let drafter_bytes = if drafter_inspect.is_some() {
        MemoryGuard::qwen4_drafter_bytes(fp8_dense)
    } else {
        0
    };

    println!();
    println!("=== Memory Budget (fp8_dense={fp8_dense}) ===");
    println!(
        "Active text   : {} bytes ({:.3} GiB)",
        weights_bytes,
        weights_bytes as f64 / GIB as f64
    );
    println!(
        "Drafter       : {} bytes ({:.3} GiB){}",
        drafter_bytes,
        drafter_bytes as f64 / GIB as f64,
        if drafter_inspect.is_some() {
            ""
        } else {
            " (not loaded)"
        }
    );
    println!(
        "Fixed state   : {} bytes ({:.2} MiB) per lane",
        MemoryGuard::qwen4_fixed_state_per_lane_bytes(),
        MemoryGuard::qwen4_fixed_state_per_lane_bytes() as f64 / MIB as f64
    );
    println!(
        "Growing state : {} bytes/token ({:.2} KiB/token)",
        MemoryGuard::qwen4_state_bytes_per_token(),
        round2(MemoryGuard::qwen4_state_bytes_per_token() as f64 / 1024.0)
    );
    println!(
        "State tiers   : 262,144 tok -> {:.2} GiB | 524,288 tok -> {:.2} GiB | 1,048,576 tok -> {:.2} GiB",
        round2(bare_runtime::mem_guard::qwen4::context_state_bytes(262_144) as f64 / GIB as f64),
        round2(bare_runtime::mem_guard::qwen4::context_state_bytes(524_288) as f64 / GIB as f64),
        round2(bare_runtime::mem_guard::qwen4::context_state_bytes(1_048_576) as f64 / GIB as f64)
    );
    let mut budgets = vec![
        (String::from("128 GiB"), 128 * GIB),
        (String::from("64 GiB"), 64 * GIB),
    ];
    if let Some(cap) = mem_cfg.max_mem_bytes {
        if cap != 128 * GIB && cap != 64 * GIB {
            budgets.push((format!("{:.0} GiB cap", cap as f64 / GIB as f64), cap));
        }
    }
    for (label, total) in budgets {
        println!(
            "{}",
            qwen4_budget_row(&label, total, weights_bytes, drafter_bytes)
        );
    }
    println!(
        "Cold-Load Time: {:.1} ms",
        t0.elapsed().as_secs_f64() * 1000.0
    );
    Ok(())
}

fn qwen4_config_shard_rows() -> usize {
    bare_model::qwen4_config::PLE_NGRAM_SHARD_ROWS
}

/// Images spliced into a prompt: (token offset of the image, image payload, image token count).
type ImageSpans<T> = Vec<(usize, T, usize)>;
/// A tokenized multimodal prompt: token ids, the encoded image embeddings, and where they go.
type MultimodalPrompt = (Vec<u32>, Vec<DeviceBuffer>, ImageSpans<u64>);

fn build_multimodal_prompt(
    tokenizer: &BareTokenizer,
    text: &str,
    image_sources: &[String],
    reasoning_effort: f32,
    vision: &VisionEngine,
    engine: &InklingEngine,
) -> Result<MultimodalPrompt, String> {
    let mut ids = tokenizer.encode(
        &format!("<|message_system|><|content_text|>Thinking effort level: {reasoning_effort}<|end_message|>"),
        false,
    )?;
    let mut bufs = Vec::with_capacity(image_sources.len());
    let mut spans = Vec::with_capacity(image_sources.len());
    let placeholder = image_placeholder_token_id();

    for src in image_sources {
        let bytes = load_image_source(src)?;
        let (buf, num_tokens) = vision.encode_image(engine.stream(), &bytes)?;
        let ptr = buf.as_device_ptr();
        bufs.push(buf);

        let prefix = tokenizer.encode("<|message_user|><|content_image|>", false)?;
        ids.extend_from_slice(&prefix);
        let vis_start = ids.len();
        ids.resize(vis_start + num_tokens, placeholder);
        spans.push((vis_start, ptr, num_tokens));
        let suffix = tokenizer.encode("<|end_message|>", false)?;
        ids.extend_from_slice(&suffix);
    }

    let suffix = if reasoning_effort == 0.0 {
        "<|content_text|>"
    } else {
        ""
    };
    let text_turn = tokenizer.encode(
        &format!("<|message_user|><|content_text|>{text}<|end_message|><|message_model|>{suffix}"),
        false,
    )?;
    ids.extend_from_slice(&text_turn);
    Ok((ids, bufs, spans))
}

fn run_inference(args: &[String]) -> Result<(), String> {
    let mut model_dir: Option<PathBuf> = None;
    let mut prompt = String::from("What is the capital of France? Answer in one word.");
    let mut images: Vec<String> = Vec::new();
    let mut max_tokens: usize = 64;
    let mut max_seq_len: Option<usize> = None;
    let mut draft_steps: usize = DRAFT_STEPS_AUTO;
    let mut raw_prompt = false;
    let mut prefill_chunk: Option<usize> = None;
    let mut exact_prefill = false;
    let mut fp8_dense = false;
    let mut use_spec = false;
    let mut drafter_choice = DrafterChoice::Dspark;
    let mut sampling = SamplingParams::default();
    let mut reasoning_effort: f32 = 0.0;
    let mut mem_cfg = MemoryGuardConfig::default();
    let mut shortlist = ShortlistFlags::default();
    let mut lora_flags = qwen4_cli::LoraFlags::default();
    let mut system: Option<String> = None;
    let mut json_schema: Option<String> = None;

    let mut i = 0;
    while i < args.len() {
        if shortlist.parse_flag(args, &mut i)? || lora_flags.parse_flag(args, &mut i)? {
            i += 1;
            continue;
        }
        match args[i].as_str() {
            "--prompt" => prompt = parse_str_flag(args, &mut i, "--prompt")?,
            "--image" => images.push(parse_str_flag(args, &mut i, "--image")?),
            "--max-tokens" => {
                max_tokens = parse_u64_flag(args, &mut i, "--max-tokens")? as usize;
            }
            "--max-seq-len" => {
                max_seq_len = Some(parse_u64_flag(args, &mut i, "--max-seq-len")? as usize);
            }
            "--draft-steps" => {
                draft_steps = parse_draft_steps_flag(args, &mut i)?;
            }
            "--prefill-chunk" => prefill_chunk = Some(parse_prefill_chunk_flag(args, &mut i)?),
            "--exact-prefill" => exact_prefill = true,
            "--fp8-dense" => fp8_dense = true,
            "--drafter" => {
                drafter_choice = parse_drafter_flag(args, &mut i)?;
                use_spec = true;
            }
            "--temperature" => {
                sampling.temperature = parse_f32_flag(args, &mut i, "--temperature")?
            }
            "--top-p" => sampling.top_p = parse_f32_flag(args, &mut i, "--top-p")?,
            "--seed" => sampling.seed = Some(parse_u64_flag(args, &mut i, "--seed")?),
            "--stop" => sampling.stop.push(parse_str_flag(args, &mut i, "--stop")?),
            "--reasoning-effort" => {
                let s = parse_str_flag(args, &mut i, "--reasoning-effort")?;
                reasoning_effort = parse_reasoning_effort_str(&s)?;
            }
            "--max-mem-gb" => {
                let gb = parse_u64_flag(args, &mut i, "--max-mem-gb")?;
                mem_cfg.max_mem_bytes = Some(gb.saturating_mul(GIB));
            }
            "--os-reserve-gb" => {
                let gb = parse_u64_flag(args, &mut i, "--os-reserve-gb")?;
                mem_cfg.os_reserve_bytes = Some(gb.saturating_mul(GIB));
            }
            "--raw" => raw_prompt = true,
            "--system" => system = Some(parse_str_flag(args, &mut i, "--system")?),
            "--json-schema" => json_schema = Some(parse_str_flag(args, &mut i, "--json-schema")?),
            "--spec" => use_spec = true,
            "-h" | "--help" => {
                println!(
                    "USAGE: bare run <model_dir_or_hf_repo> [--prompt <text>] [--image <path>] [--max-tokens <N>] [--max-seq-len <N>] [--draft-steps <auto|1..=7>] [--prefill-chunk <1..=4096>] [--exact-prefill] [--temperature <F>] [--top-p <F>] [--seed <N>] [--stop <S>] [--reasoning-effort <level>] [--raw] [--system <text>] [--json-schema <spec>] [--spec | --drafter <dflash2|dspark|path>] [--fp8-dense] [--shortlist-len <N>] [--no-shortlist]"
                );
                return Ok(());
            }
            other if !other.starts_with('-') && model_dir.is_none() => {
                model_dir = Some(PathBuf::from(other));
            }
            other => return Err(format!("unexpected argument for `bare run`: {other}")),
        }
        i += 1;
    }

    let model_spec =
        model_dir.ok_or_else(|| String::from("usage: bare run <model_dir_or_hf_repo> ..."))?;
    let dir = resolve_model_dir(&model_spec.to_string_lossy(), use_spec)?;
    if is_qwen4_dir(&dir) {
        reject_multimodal_inputs(images.len(), 0)?;
        let mut opts = qwen4_cli_opts(
            fp8_dense,
            use_spec,
            &drafter_choice,
            max_seq_len,
            1,
            &mem_cfg,
            None,
        );
        opts.shortlist_len = shortlist.for_qwen4();
        opts.no_shortlist = shortlist.disabled;
        opts.system = system;
        opts.json_schema = json_schema;
        opts.draft_steps = draft_steps;
        opts.lora_flags = lora_flags;
        opts.reasoning_effort = Some(reasoning_effort.to_string());
        let req = qwen4_cli::RunRequest {
            prompt: prompt.clone(),
            raw: raw_prompt,
            max_tokens,
        };
        return qwen4_cli::run_qwen4(&dir, &opts, &req);
    }
    if ModelKind::detect(&dir)? == ModelKind::Qwen3Moe {
        warn_no_spec(use_spec, draft_steps);
        let opts = qwen_cli::QwenOpts {
            max_seq_len,
            prefill_chunk,
            exact_prefill,
            fp8_lm_head: fp8_dense,
            mem_cfg,
        };
        return qwen_cli::run_inference(
            &dir,
            opts,
            &prompt,
            raw_prompt,
            max_tokens,
            &sampling,
            reasoning_effort,
        );
    }
    let t_load = Instant::now();

    let cfg = InklingModelConfig::from_file(dir.join("config.json"))?;
    let quant = QuantConfig::from_file(dir.join("hf_quant_config.json"))?;
    let main_st = SafetensorsArchive::open(dir.join("model-00001-of-00001.safetensors"))?;
    let text_weights = InklingTextWeights::bind(&main_st, &cfg, &quant, ShardConfig::default())?;
    let tokenizer = BareTokenizer::from_dir(&dir)?;

    let guard = MemoryGuard::new(mem_cfg);
    let eff_max_seq_len = resolve_max_seq_len(
        max_seq_len,
        &guard,
        text_weights.total_bytes as u64,
        use_spec,
    )?;
    let dev = CudaDevice::get(0).map_err(|e| e.to_string())?;
    let ctx = CudaContext::primary(&dev).map_err(|e| e.to_string())?;
    let comm = Arc::new(NoopCommunicator);

    let mut engine = InklingEngine::new(
        ctx,
        &main_st,
        &text_weights,
        cfg.clone(),
        &guard,
        comm,
        eff_max_seq_len,
    )?;
    let lora_cfg = qwen4_cli::LoraCliConfig::build(&lora_flags, true)?;
    if !lora_cfg.specs.is_empty() {
        let _ = engine.load_lora_adapters(&lora_cfg.specs, lora_cfg.merge)?;
        let fp = activate_inkling_lora(&mut engine, &lora_cfg, lora_cfg.default_name(), |_, _| {})?;
        println!(
            "Inkling LoRA: active={} fp={} adapters=[{}]",
            lora_cfg.default_name().unwrap_or("base"),
            qwen4_cli::adapter_hex(&fp),
            lora_cfg.summary()
        );
    }
    if fp8_dense {
        engine.enable_fp8_dense(&guard)?;
    }
    if let Some(n) = prefill_chunk {
        engine.set_prefill_chunk(n);
    }
    engine.set_exact_prefill(exact_prefill);

    let mut dspark_opt = if use_spec {
        Some(load_drafter(
            &drafter_choice,
            &dir,
            &cfg,
            &engine,
            &guard,
            eff_max_seq_len,
            shortlist.for_inkling(),
            shortlist.disabled,
        )?)
    } else {
        None
    };
    let vision_opt = if !images.is_empty() {
        let vcfg = cfg
            .vision_config
            .clone()
            .ok_or_else(|| String::from("model config.json has no vision_config"))?;
        Some(VisionEngine::load(&dir, vcfg, &guard)?)
    } else {
        None
    };
    let load_ms = t_load.elapsed().as_secs_f64() * 1000.0;

    let (prompt_ids, _vis_bufs, vis_spans) = if let Some(vision) = vision_opt.as_ref() {
        build_multimodal_prompt(
            &tokenizer,
            &prompt,
            &images,
            reasoning_effort,
            vision,
            &engine,
        )?
    } else {
        let formatted = if raw_prompt {
            prompt.clone()
        } else {
            format_chat_prompt(None, &prompt, reasoning_effort)
        };
        (tokenizer.encode(&formatted, false)?, Vec::new(), Vec::new())
    };

    if let Some(dspark) = dspark_opt.as_mut() {
        let gen = if sampling.is_greedy() && sampling.stop.is_empty() {
            generate_speculative_with_lookup_history(
                &mut engine,
                dspark,
                &prompt_ids,
                &prompt_ids,
                &vis_spans,
                max_tokens,
                draft_steps,
                &mut |_| true,
            )?
        } else {
            generate_speculative_sampled_stream(
                &mut engine,
                dspark,
                &prompt_ids,
                &vis_spans,
                max_tokens,
                draft_steps,
                &sampling,
                &mut |_| true,
            )?
        };
        let text = tokenizer.decode(&gen.token_ids, false)?;
        println!(
            "=== BARE Inference ({} Speculative, K={}, mean_K={:.2}) ===",
            dspark.name(),
            format_draft_steps(gen.draft_steps),
            gen.mean_draft_steps
        );
        println!(
            "Cold Load  : {:.1} ms (mode={})",
            load_ms,
            engine.load_mode()
        );
        println!("Prompt Toks: {}", prompt_ids.len());
        println!("Prefill    : {:.1} ms", gen.prefill_ms);
        println!(
            "Decode     : {} tokens in {:.1} ms ({:.2} tok/s | steps={} | mean_accept={:.2})",
            gen.token_ids.len(),
            gen.decode_ms,
            gen.decode_tok_s,
            gen.steps,
            gen.mean_accept_len
        );
        println!("Token IDs  : {:?}", gen.token_ids);
        println!("Output     : {text}");
    } else {
        let gen = engine.generate_sampled_multimodal_stream(
            &prompt_ids,
            &vis_spans,
            max_tokens,
            &sampling,
            &mut |_| true,
        )?;
        let text = tokenizer.decode(&gen.token_ids, false)?;

        println!("=== BARE Inference ===");
        println!(
            "Cold Load  : {:.1} ms (mode={})",
            load_ms,
            engine.load_mode()
        );
        println!("Graph Cap  : {:.1} ms", engine.graph_capture_ms);
        println!("Prompt Toks: {}", prompt_ids.len());
        println!("Prefill    : {:.1} ms", gen.prefill_ms);
        println!(
            "Decode     : {} tokens in {:.1} ms ({:.2} tok/s)",
            gen.token_ids.len(),
            gen.decode_ms,
            gen.decode_tok_s
        );
        println!("Token IDs  : {:?}", gen.token_ids);
        println!("Output     : {text}");
    }
    Ok(())
}

/// Target-only greedy decoding through the same block-verify kernel used by
/// speculative verification. `InklingEngine::generate_greedy` takes the CUDA
/// graphed single-token path, whose logits differ in the last bits from the
/// block path; using the block path for the A/B baseline keeps parity checks
/// apples-to-apples (both are exact target argmax, neither uses a drafter).
fn generate_target_verify_greedy(
    engine: &mut InklingEngine,
    prompt_ids: &[u32],
    max_new: usize,
) -> Result<GenOutput, String> {
    let t_pre = Instant::now();
    let mut last = engine.prefill_chunked(prompt_ids, &[], |_, _, _, _| Ok(()))?;
    let prefill_ms = t_pre.elapsed().as_secs_f64() * 1000.0;
    let eos = engine.config().eos_token_id;
    let mut token_ids = Vec::with_capacity(max_new);
    let t_dec = Instant::now();
    while token_ids.len() < max_new {
        token_ids.push(last);
        if last == eos || token_ids.len() == max_new {
            break;
        }
        let (argmax, _) = engine.verify_block_argmax(&[last])?;
        engine.commit_verified(1)?;
        last = argmax[0];
    }
    let decode_ms = t_dec.elapsed().as_secs_f64() * 1000.0;
    let decode_tok_s = if decode_ms > 0.0 {
        token_ids.len().saturating_sub(1) as f64 / (decode_ms / 1000.0)
    } else {
        0.0
    };
    Ok(GenOutput {
        token_ids,
        prefill_ms,
        decode_ms,
        decode_tok_s,
    })
}

fn run_bench(args: &[String]) -> Result<(), String> {
    let mut model_dir: Option<PathBuf> = None;
    let mut tokens: usize = 64;
    let mut max_seq_len: Option<usize> = None;
    let mut draft_steps: usize = DRAFT_STEPS_AUTO;
    let mut prompt = String::from("The capital of France is");
    let mut chat = false;
    let mut reasoning_effort = None;
    let mut prefill_chunk: Option<usize> = None;
    let mut exact_prefill = false;
    let mut fp8_dense = false;
    let mut use_spec = false;
    let mut drafter_choice = DrafterChoice::Dspark;
    let mut mem_cfg = MemoryGuardConfig::default();
    let mut warmup: usize = 0;
    let mut iters: usize = 1;
    let mut shortlist = ShortlistFlags::default();
    let mut lora_flags = qwen4_cli::LoraFlags::default();
    let mut json_schema: Option<String> = None;
    let mut ssd_dir: Option<PathBuf> = None;
    let mut verify_baseline = false;

    let mut i = 0;
    while i < args.len() {
        if shortlist.parse_flag(args, &mut i)? || lora_flags.parse_flag(args, &mut i)? {
            i += 1;
            continue;
        }
        if parse_bench_timing_flag(args, &mut i, &mut warmup, &mut iters)? {
            i += 1;
            continue;
        }
        match args[i].as_str() {
            "--tokens" => tokens = parse_u64_flag(args, &mut i, "--tokens")? as usize,
            "--verify-baseline" => verify_baseline = true,
            "--json-schema" => json_schema = Some(parse_str_flag(args, &mut i, "--json-schema")?),
            "--ssd-cache-dir" => {
                ssd_dir = Some(PathBuf::from(parse_str_flag(
                    args,
                    &mut i,
                    "--ssd-cache-dir",
                )?))
            }
            "--max-seq-len" => {
                max_seq_len = Some(parse_u64_flag(args, &mut i, "--max-seq-len")? as usize);
            }
            "--draft-steps" => {
                draft_steps = parse_draft_steps_flag(args, &mut i)?;
            }
            "--prefill-chunk" => prefill_chunk = Some(parse_prefill_chunk_flag(args, &mut i)?),
            "--exact-prefill" => exact_prefill = true,
            "--fp8-dense" => fp8_dense = true,
            "--drafter" => {
                drafter_choice = parse_drafter_flag(args, &mut i)?;
                use_spec = true;
            }
            "--prompt" => prompt = parse_str_flag(args, &mut i, "--prompt")?,
            "--chat" => chat = true,
            "--reasoning-effort" => {
                let value = parse_str_flag(args, &mut i, "--reasoning-effort")?;
                reasoning_effort = Some(parse_reasoning_effort_str(&value)?);
            }
            "--spec" => use_spec = true,
            "--max-mem-gb" => {
                let gb = parse_u64_flag(args, &mut i, "--max-mem-gb")?;
                mem_cfg.max_mem_bytes = Some(gb.saturating_mul(GIB));
            }
            "--os-reserve-gb" => {
                let gb = parse_u64_flag(args, &mut i, "--os-reserve-gb")?;
                mem_cfg.os_reserve_bytes = Some(gb.saturating_mul(GIB));
            }
            "-h" | "--help" => {
                println!(
                    "USAGE: bare bench <model_dir_or_hf_repo> [--tokens <N>] [--warmup <N>] [--iters <N>] [--max-seq-len <N>] [--draft-steps <auto|1..=7>] [--prefill-chunk <1..=4096>] [--exact-prefill] [--prompt <text>] [--chat [--reasoning-effort <level>]] [--spec | --drafter <dflash2|dspark|path>] [--fp8-dense] [--shortlist-len <N>] [--no-shortlist] [--verify-baseline] [--json-schema <spec>]"
                );
                return Ok(());
            }
            other if !other.starts_with('-') && model_dir.is_none() => {
                model_dir = Some(PathBuf::from(other));
            }
            other => return Err(format!("unexpected argument for `bare bench`: {other}")),
        }
        i += 1;
    }

    if !chat && reasoning_effort.is_some() {
        return Err("--reasoning-effort requires --chat in bare bench".into());
    }
    let reasoning_effort = reasoning_effort.unwrap_or(0.9);
    let model_spec =
        model_dir.ok_or_else(|| String::from("usage: bare bench <model_dir_or_hf_repo> ..."))?;
    let dir = resolve_model_dir(&model_spec.to_string_lossy(), use_spec)?;
    if is_qwen4_dir(&dir) {
        let mut opts = qwen4_cli_opts(
            fp8_dense,
            use_spec,
            &drafter_choice,
            max_seq_len,
            1,
            &mem_cfg,
            None,
        );
        opts.warmup = warmup;
        opts.iters = iters;
        opts.shortlist_len = shortlist.for_qwen4();
        opts.no_shortlist = shortlist.disabled;
        opts.json_schema = json_schema;
        opts.draft_steps = draft_steps;
        opts.lora_flags = lora_flags;
        opts.reasoning_effort = Some(reasoning_effort.to_string());
        opts.ssd_cache = ssd_dir.map(|dir| SsdCacheConfig::new(dir, ssd_budget_from_env()));
        let req = qwen4_cli::RunRequest {
            prompt: prompt.clone(),
            raw: !chat,
            max_tokens: tokens,
        };
        return qwen4_cli::bench_qwen4(&dir, &opts, &req);
    }
    if ModelKind::detect(&dir)? == ModelKind::Qwen3Moe {
        warn_no_spec(use_spec, draft_steps);
        let opts = qwen_cli::QwenOpts {
            max_seq_len,
            prefill_chunk,
            exact_prefill,
            fp8_lm_head: fp8_dense,
            mem_cfg,
        };
        let prompt = if chat {
            bare_model::render_qwen_chat(
                &[serde_json::json!({"role": "user", "content": prompt})],
                reasoning_effort,
            )
        } else {
            prompt
        };
        return qwen_cli::run_bench(&dir, opts, &prompt, tokens);
    }
    let t_load = Instant::now();

    let cfg = InklingModelConfig::from_file(dir.join("config.json"))?;
    let quant = QuantConfig::from_file(dir.join("hf_quant_config.json"))?;
    let main_st = SafetensorsArchive::open(dir.join("model-00001-of-00001.safetensors"))?;
    let text_weights = InklingTextWeights::bind(&main_st, &cfg, &quant, ShardConfig::default())?;
    let tokenizer = BareTokenizer::from_dir(&dir)?;

    let guard = MemoryGuard::new(mem_cfg);
    let eff_max_seq_len = resolve_max_seq_len(
        max_seq_len,
        &guard,
        text_weights.total_bytes as u64,
        use_spec,
    )?;
    let dev = CudaDevice::get(0).map_err(|e| e.to_string())?;
    let ctx = CudaContext::primary(&dev).map_err(|e| e.to_string())?;
    let comm = Arc::new(NoopCommunicator);

    let mut engine = InklingEngine::new(
        ctx,
        &main_st,
        &text_weights,
        cfg.clone(),
        &guard,
        comm,
        eff_max_seq_len,
    )?;
    let lora_cfg = qwen4_cli::LoraCliConfig::build(&lora_flags, true)?;
    if !lora_cfg.specs.is_empty() {
        let _ = engine.load_lora_adapters(&lora_cfg.specs, lora_cfg.merge)?;
        let fp = activate_inkling_lora(&mut engine, &lora_cfg, lora_cfg.default_name(), |_, _| {})?;
        println!(
            "Inkling LoRA: active={} fp={} adapters=[{}]",
            lora_cfg.default_name().unwrap_or("base"),
            qwen4_cli::adapter_hex(&fp),
            lora_cfg.summary()
        );
    }
    if fp8_dense {
        engine.enable_fp8_dense(&guard)?;
    }
    if let Some(n) = prefill_chunk {
        engine.set_prefill_chunk(n);
    }
    engine.set_exact_prefill(exact_prefill);

    let mut dspark_opt = if use_spec {
        Some(load_drafter(
            &drafter_choice,
            &dir,
            &cfg,
            &engine,
            &guard,
            eff_max_seq_len,
            shortlist.for_inkling(),
            shortlist.disabled,
        )?)
    } else {
        None
    };
    let load_ms = t_load.elapsed().as_secs_f64() * 1000.0;

    let prompt = if chat {
        format_chat_prompt(None, &prompt, reasoning_effort)
    } else {
        prompt
    };
    let prompt_ids = tokenizer.encode(&prompt, false)?;
    let bench_iters = iters.max(1);

    // Shared instrumentation for greedy parity: every timed iteration must
    // produce the same FNV-1a token hash as the plain and shortlist runs.
    let mut prefill_sum = 0.0f64;
    let mut decode_sum = 0.0f64;
    let mut decode_best = 0.0f64;
    let mut ttft_sum = 0.0f64;
    let mut mean_k_sum = 0.0f64;
    let mut accept_sum = 0.0f64;
    let mut generated = 0usize;
    let mut hashes: Vec<u64> = Vec::with_capacity(bench_iters);
    let mut graph_ms = 0.0f64;

    if let Some(dspark) = dspark_opt.as_mut() {
        for _ in 0..warmup {
            engine.reset_caches()?;
            let _ = generate_speculative_with_lookup_history(
                &mut engine,
                dspark,
                &prompt_ids,
                &prompt_ids,
                &[],
                tokens.min(16),
                draft_steps,
                &mut |_| true,
            )?;
        }
        let mut last = None;
        for _ in 0..bench_iters {
            engine.reset_caches()?;
            let gen = generate_speculative_with_lookup_history(
                &mut engine,
                dspark,
                &prompt_ids,
                &prompt_ids,
                &[],
                tokens,
                draft_steps,
                &mut |_| true,
            )?;
            prefill_sum += prompt_ids.len() as f64 / (gen.prefill_ms / 1000.0).max(f64::EPSILON);
            decode_sum += gen.decode_tok_s;
            decode_best = decode_best.max(gen.decode_tok_s);
            ttft_sum += gen.prefill_ms;
            mean_k_sum += gen.mean_draft_steps;
            accept_sum += gen.accept_rate_pct;
            generated += gen.token_ids.len();
            hashes.push(fnv1a_tokens(&gen.token_ids));
            last = Some(gen);
        }
        if let Some(gen) = last {
            println!(
                "=== BARE Benchmark ({} Speculative, K={}, warmup={warmup}, iters={bench_iters}) ===",
                dspark.name(),
                format_draft_steps(gen.draft_steps)
            );
            println!(
                "Cold Load      : {:.1} ms (mode={})",
                load_ms,
                engine.load_mode()
            );
            println!("Prompt Toks    : {}", prompt_ids.len());
            println!("Generated Toks : {}", gen.token_ids.len());
            println!(
                "Prefill Chunk  : {} rows (engine arena {:.0} MiB)",
                engine.prefill_chunk().min(engine.prefill_capacity()),
                engine.arena_bytes() as f64 / (1024.0 * 1024.0)
            );
            println!(
                "Final Decode   : {} tokens in {:.1} ms ({:.2} tok/s | steps={} | tokens/step={:.2})",
                gen.token_ids.len(),
                gen.decode_ms,
                gen.decode_tok_s,
                gen.steps,
                gen.mean_accept_len
            );
            println!(
                "TPOT / Spec    : mean={:.2} ms | median={:.2} ms | accept_rate={:.1}% | unique_experts/layer={:.1}",
                gen.mean_tpot_ms,
                gen.median_tpot_ms,
                gen.accept_rate_pct,
                gen.mean_unique_experts_per_layer
            );
            println!(
                "Draft Length   : mean_K={:.2} | k_switches={}",
                gen.mean_draft_steps, gen.k_switches
            );
            if let Some(lookup_steps) = gen.lookup_steps {
                println!("Suffix Lookup  : lookup_steps={lookup_steps}/{}", gen.steps);
            }
            println!(
                "Breakdown      : draft={:.1} ms | verify={:.1} ms | commit={:.1} ms",
                gen.draft_ms, gen.verify_ms, gen.commit_ms
            );
        }
    } else {
        for _ in 0..warmup {
            engine.reset_caches()?;
            if verify_baseline {
                let _ = generate_target_verify_greedy(&mut engine, &prompt_ids, 4)?;
            } else {
                let _ = engine.generate_greedy(&prompt_ids, 4)?;
            }
        }
        graph_ms = engine.graph_capture_ms;
        let mut last = None;
        for _ in 0..bench_iters {
            engine.reset_caches()?;
            let gen = if verify_baseline {
                generate_target_verify_greedy(&mut engine, &prompt_ids, tokens)?
            } else {
                engine.generate_greedy(&prompt_ids, tokens)?
            };
            prefill_sum += prompt_ids.len() as f64 / (gen.prefill_ms / 1000.0).max(f64::EPSILON);
            decode_sum += gen.decode_tok_s;
            decode_best = decode_best.max(gen.decode_tok_s);
            ttft_sum += gen.prefill_ms;
            generated += gen.token_ids.len();
            hashes.push(fnv1a_tokens(&gen.token_ids));
            last = Some(gen);
        }
        if let Some(gen) = last {
            println!("=== BARE Benchmark (greedy, warmup={warmup}, iters={bench_iters}) ===");
            println!(
                "Cold Load    : {:.1} ms (mode={})",
                load_ms,
                engine.load_mode()
            );
            println!("Graph Capture: {:.1} ms", graph_ms);
            println!("Prompt Toks  : {}", prompt_ids.len());
            println!(
                "Final Decode : {} tokens in {:.1} ms ({:.2} tok/s | ~{:.1} GB/s effective)",
                gen.token_ids.len(),
                gen.decode_ms,
                gen.decode_tok_s,
                gen.decode_tok_s * 5.35
            );
        }
    }

    let n = bench_iters as f64;
    let output_hash = format!("{:016x}", hashes.last().copied().unwrap_or_default());
    let deterministic = hashes.windows(2).all(|pair| pair[0] == pair[1]);
    let json = serde_json::json!({
        "model": dir.to_string_lossy(),
        "spec": use_spec,
        "verify_baseline": verify_baseline && !use_spec,
        "fp8_dense": fp8_dense,
        "drafter": dspark_opt.as_ref().map(|d| d.name()),
        "shortlist_len": shortlist.for_inkling(),
        "no_shortlist": shortlist.disabled,
        "warmup": warmup,
        "iters": bench_iters,
        "prompt_tokens": prompt_ids.len(),
        "completion_tokens": generated / bench_iters,
        "cold_load_ms": load_ms,
        "graph_capture_ms": graph_ms,
        "ttft_ms": ttft_sum / n,
        "prefill_tok_s": prefill_sum / n,
        "decode_tok_s": decode_sum / n,
        "decode_tok_s_best": decode_best,
        "mean_k": mean_k_sum / n,
        "accept_rate_pct": accept_sum / n,
        "output_hash": output_hash,
        "deterministic": deterministic,
        "lora": lora_cfg.default_name(),
        "lora_merge": lora_cfg.merge,
        "lora_scale": lora_cfg.scale,
    });
    println!("BARE_BENCH_JSON {json}");
    println!(
        "Inkling bench: load {:.1} ms | TTFT {:.1} ms | prefill {:.1} tok/s | decode {:.1} tok/s (best {:.1}) | mean_k {:.2} | accept {:.1}% | hash {} | deterministic {}",
        load_ms,
        ttft_sum / n,
        prefill_sum / n,
        decode_sum / n,
        decode_best,
        mean_k_sum / n,
        accept_sum / n,
        output_hash,
        deterministic
    );
    Ok(())
}

fn response_schema(format: &ResponseFormat) -> Result<Option<Schema>, String> {
    match format {
        ResponseFormat::Text => Ok(None),
        ResponseFormat::JsonObject => Ok(Some(Schema::object())),
        ResponseFormat::JsonSchema(value) => Schema::compile(value).map(Some),
    }
}

/// Shared, non-speculative target decoding from the already-prefilled logits.
#[allow(clippy::too_many_arguments)] // engine, step closure, sampler and the request's accounting
fn decode_structured<E: BareModelEngine>(
    engine: &mut E,
    initial_logits: Option<Vec<f32>>,
    mut advance: impl FnMut(&mut E, u32) -> Result<&[f32], String>,
    sampler: &mut StructuredSampler<'_>,
    params: &GenerateParams,
    prompt_tokens: usize,
    t_request: Instant,
    on_event: &mut dyn FnMut(StreamEvent) -> bool,
) -> Result<GenerateStats, String> {
    let sampling = SamplingParams {
        temperature: params.temperature,
        top_p: params.top_p,
        seed: params.seed,
        stop: Vec::new(),
    };
    let started = Instant::now();
    let mut stats = GenerateStats {
        prompt_tokens,
        finish_reason: "length".into(),
        ..Default::default()
    };
    let vocab = engine.vocab_size();
    let mut logits = initial_logits.as_deref().unwrap_or_else(|| engine.logits());
    for step in 0..params.max_tokens {
        let token = sampler.next(logits, vocab, &sampling)?;
        stats.completion_tokens += 1;
        let event = match sampler.accept(token)? {
            StructuredEvent::Boundary => None,
            StructuredEvent::Reasoning(text) if !text.is_empty() => {
                Some(StreamEvent::Reasoning(text))
            }
            StructuredEvent::Content(text) if !text.is_empty() => Some(StreamEvent::Content(text)),
            StructuredEvent::End => {
                stats.finish_reason = "stop".into();
                break;
            }
            _ => None,
        };
        if let Some(event) = event {
            stats
                .ttft_ms
                .get_or_insert_with(|| t_request.elapsed().as_secs_f64() * 1000.0);
            if !on_event(event) {
                break;
            }
        }
        if sampler.closed() {
            stats.finish_reason = "stop".into();
            break;
        }
        if step + 1 == params.max_tokens || engine.pos() >= engine.max_seq_len() {
            if sampler.complete() {
                stats.finish_reason = "stop".into();
            }
            break;
        }
        logits = advance(engine, token)?;
    }
    stats.decode_tok_s =
        Some(stats.completion_tokens.saturating_sub(1) as f64 / started.elapsed().as_secs_f64());
    Ok(stats)
}

struct BareBackend {
    prefix: PrefixCache,
    vision: Option<VisionEngine>,
    dspark: Option<SpecDrafter>,
    engine: InklingEngine,
    tokenizer: BareTokenizer,
    model_id: String,
    model_dir: PathBuf,
    guard: MemoryGuard,
    draft_steps: usize,
    structured_vocab: std::sync::OnceLock<Result<TokenVocabulary, String>>,
    lora: qwen4_cli::LoraCliConfig,
}

struct MultiLaneBareBackend {
    inner: BareBackend,
    batch: InklingBatchEngine,
    max_lanes: usize,
}

struct ActiveHttpLane {
    slot: usize,
    job_idx: usize,
    choice_idx: usize,
    prompt_tokens: usize,
    max_tokens: usize,
    stops: Vec<String>,
    parser: InklingStreamParser,
    content_tail: String,
    t_req: Instant,
    t_dec: Instant,
    ttft_ms: Option<f64>,
    emitted: usize,
    stopped_by_seq: bool,
}

impl MultiLaneBareBackend {
    fn emit_lane_token(
        tokenizer: &BareTokenizer,
        lane: &mut ActiveHttpLane,
        job: &BatchRequest,
        tok: u32,
    ) -> bool {
        if lane.ttft_ms.is_none() {
            lane.ttft_ms = Some(lane.t_req.elapsed().as_secs_f64() * 1000.0);
        }
        lane.emitted += 1;
        for ev in lane.parser.push_token(tok, tokenizer) {
            let mapped = match ev {
                ParsedDelta::Reasoning(r) => StreamEvent::Reasoning(r),
                ParsedDelta::Content(c) => {
                    if !lane.stops.is_empty() {
                        lane.content_tail.push_str(&c);
                        if let Some(cut) = find_stop_suffix(&lane.content_tail, &lane.stops) {
                            let keep_len = lane.content_tail.len() - cut;
                            let emit_part = if c.len() > keep_len {
                                c[..c.len() - keep_len].to_string()
                            } else {
                                String::new()
                            };
                            lane.stopped_by_seq = true;
                            if !emit_part.is_empty()
                                && !job.event(lane.choice_idx, StreamEvent::Content(emit_part))
                            {
                                return false;
                            }
                            return false;
                        }
                        if lane.content_tail.len() > 256 {
                            let trim = lane.content_tail.len() - 256;
                            if lane.content_tail.is_char_boundary(trim) {
                                lane.content_tail.drain(..trim);
                            }
                        }
                    }
                    StreamEvent::Content(c)
                }
                ParsedDelta::ToolCall {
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
            if !job.event(lane.choice_idx, mapped) {
                return false;
            }
        }
        !lane.stopped_by_seq
    }

    fn finish_lane(lane: ActiveHttpLane, job: &BatchRequest) {
        let dec_s = lane.t_dec.elapsed().as_secs_f64();
        let decode_tok_s =
            (dec_s > 0.0 && lane.emitted > 1).then_some((lane.emitted - 1) as f64 / dec_s);
        let finish_reason = if lane.emitted >= lane.max_tokens && !lane.stopped_by_seq {
            "length"
        } else {
            "stop"
        };
        let _ = job.finish(
            lane.choice_idx,
            Ok(GenerateStats {
                prompt_tokens: lane.prompt_tokens,
                cached_tokens: 0,
                completion_tokens: lane.emitted,
                finish_reason: finish_reason.into(),
                ttft_ms: lane.ttft_ms,
                decode_tok_s,
                prefix_cache_hit: Some(false),
                ..Default::default()
            }),
        );
    }
}

impl BatchInferenceBackend for MultiLaneBareBackend {
    fn model_id(&self) -> &str {
        InferenceBackend::model_id(&self.inner)
    }

    fn max_batch_size(&self) -> usize {
        self.max_lanes
    }

    fn listed_models(&self) -> Vec<bare_server::ServedModelInfo> {
        InferenceBackend::listed_models(&self.inner)
    }

    fn resolve_requested_model(&self, requested: Option<&str>) -> Result<String, String> {
        InferenceBackend::resolve_requested_model(&self.inner, requested)
    }

    /// Wave 2: jobs resolving to different adapter IDs may share a batch step;
    /// each lane carries its own `lora_slot` / `lora_fp`.
    fn supports_heterogeneous_models(&self) -> bool {
        true
    }

    fn validate_response_format(format: &ResponseFormat) -> Result<(), String> {
        <BareBackend as InferenceBackend>::validate_response_format(format)
    }

    fn run_batch(&mut self, jobs: Vec<BatchRequest>) {
        let mut batchable = Vec::new();
        let mut solo = Vec::new();
        for (job_idx, job) in jobs.iter().enumerate() {
            if job.count_only {
                job.finish_count(self.inner.count_tokens(&job.params));
                continue;
            }
            for choice_idx in 0..job.choices {
                if job.is_cancelled() {
                    break;
                }
                let params = job.choice_params(choice_idx);
                if !params.response_format.is_structured() && params.image_urls.is_empty() {
                    batchable.push((job_idx, choice_idx, params));
                } else {
                    solo.push((job_idx, choice_idx, params));
                }
            }
        }

        if batchable.len() == 1 {
            solo.insert(0, batchable.pop().unwrap());
        }

        for chunk in batchable.chunks(self.max_lanes) {
            let mut active: Vec<ActiveHttpLane> = Vec::with_capacity(chunk.len());
            for (job_idx, choice_idx, params) in chunk {
                let job = &jobs[*job_idx];
                if job.is_cancelled() {
                    continue;
                }
                let t_req = Instant::now();
                let prompt_ids = match inkling_request_tokens(&self.inner.tokenizer, params) {
                    Ok(ids) if !ids.is_empty() => ids,
                    Ok(_) => {
                        let _ = job.finish(*choice_idx, Err("prompt produced zero tokens".into()));
                        continue;
                    }
                    Err(e) => {
                        let _ = job.finish(*choice_idx, Err(e));
                        continue;
                    }
                };
                let prompt_tokens = prompt_ids.len();
                if !job.event(
                    *choice_idx,
                    StreamEvent::Start {
                        prompt_tokens,
                        cached_tokens: 0,
                    },
                ) {
                    continue;
                }
                let (active_lora, _) = match qwen4_cli::resolve_lora_request(
                    &self.inner.model_id,
                    params.requested_model.as_deref(),
                    &self.inner.lora,
                ) {
                    Ok(resolved) => resolved,
                    Err(e) => {
                        let _ = job.finish(*choice_idx, Err(e));
                        continue;
                    }
                };
                let sampling = SamplingParams {
                    temperature: params.temperature,
                    top_p: params.top_p,
                    seed: params.seed,
                    stop: params.stop.clone(),
                };
                let slot = match self.batch.admit_sampled_with_lora(
                    &mut self.inner.engine,
                    &prompt_ids,
                    params.max_tokens.max(1),
                    sampling,
                    active_lora.as_deref(),
                ) {
                    Ok(s) => s,
                    Err(e) => {
                        let _ = job.finish(*choice_idx, Err(e));
                        continue;
                    }
                };
                let first_tok = self.batch.lane(slot).unwrap().generated[0];
                let seq_done = self.batch.lane(slot).unwrap().done;
                let mut lane = ActiveHttpLane {
                    slot,
                    job_idx: *job_idx,
                    choice_idx: *choice_idx,
                    prompt_tokens,
                    max_tokens: params.max_tokens.max(1),
                    stops: params.stop.clone(),
                    parser: InklingStreamParser::for_prompt(params.is_chat, &prompt_ids),
                    content_tail: String::new(),
                    t_req,
                    t_dec: Instant::now(),
                    ttft_ms: None,
                    emitted: 0,
                    stopped_by_seq: false,
                };
                let keep_going =
                    Self::emit_lane_token(&self.inner.tokenizer, &mut lane, job, first_tok);
                if !keep_going || seq_done {
                    let _ = self.batch.release(slot);
                    if keep_going || lane.stopped_by_seq {
                        Self::finish_lane(lane, job);
                    }
                } else {
                    lane.t_dec = Instant::now();
                    active.push(lane);
                }
            }

            while !active.is_empty() {
                let mut kept = Vec::with_capacity(active.len());
                for lane in active {
                    if jobs[lane.job_idx].is_cancelled() {
                        let _ = self.batch.release(lane.slot);
                    } else {
                        kept.push(lane);
                    }
                }
                active = kept;
                if active.is_empty() {
                    break;
                }

                if let Err(e) = self.batch.step(&mut self.inner.engine) {
                    for lane in active.drain(..) {
                        let _ = self.batch.release(lane.slot);
                        let _ = jobs[lane.job_idx].finish(lane.choice_idx, Err(e.clone()));
                    }
                    break;
                }

                let mut next_active = Vec::with_capacity(active.len());
                for mut lane in active {
                    let job = &jobs[lane.job_idx];
                    let seq = self.batch.lane(lane.slot).unwrap();
                    let tok = *seq.generated.last().unwrap();
                    let seq_done = seq.done;
                    let keep_going =
                        Self::emit_lane_token(&self.inner.tokenizer, &mut lane, job, tok);
                    if !keep_going || seq_done {
                        let _ = self.batch.release(lane.slot);
                        if keep_going || lane.stopped_by_seq {
                            Self::finish_lane(lane, job);
                        }
                    } else {
                        next_active.push(lane);
                    }
                }
                active = next_active;
            }
        }

        for (job_idx, choice_idx, params) in solo {
            let job = &jobs[job_idx];
            if job.is_cancelled() {
                continue;
            }
            let result = self
                .inner
                .generate_stream(&params, &mut |ev| job.event(choice_idx, ev));
            let _ = job.finish(choice_idx, result);
        }
    }
}

fn inkling_request_tokens(
    tokenizer: &BareTokenizer,
    params: &GenerateParams,
) -> Result<Vec<u32>, String> {
    let formatted = if params.is_chat && !params.messages.is_empty() {
        render_chat_prompt(
            &params.messages,
            params.tools.as_deref(),
            params.tool_choice.as_ref(),
            params.reasoning_effort,
        )?
    } else if params.is_chat {
        format_chat_prompt(None, &params.prompt, params.reasoning_effort)
    } else {
        params.prompt.clone()
    };
    let mut ids = tokenizer.encode(&formatted, false)?;
    if params.response_format.is_structured()
        && params.reasoning_effort == 0.0
        && ids.last() != Some(&TOK_CONTENT_TEXT)
    {
        ids.push(TOK_CONTENT_TEXT);
    }
    Ok(ids)
}

fn inkling_message_boundary(
    tokenizer: &BareTokenizer,
    params: &GenerateParams,
    prompt: &[u32],
) -> Result<Option<usize>, String> {
    let Some(history) = history_before_last_input(&params.messages) else {
        return Ok(None);
    };
    let rendered = render_chat_history(
        history,
        params.tools.as_deref(),
        params.tool_choice.as_ref(),
        params.reasoning_effort,
    )?;
    Ok(strict_token_prefix(
        prompt,
        &tokenizer.encode(&rendered, false)?,
    ))
}

fn prefill_inkling_prefix(
    engine: &mut InklingEngine,
    drafter: &mut Option<SpecDrafter>,
    tokens: &[u32],
    visual_spans: &[(usize, u64, usize)],
) -> Result<(), String> {
    engine.prefill_chunked(tokens, visual_spans, |engine, pos, taps, count| {
        if let Some(drafter) = drafter.as_mut() {
            drafter.commit_context(engine, taps, pos, count)?;
        }
        Ok(())
    })?;
    Ok(())
}

fn expand_request_images<T>(
    ids: Vec<u32>,
    sources: &[String],
    mut encode: impl FnMut(&[u8]) -> Result<(T, usize), String>,
) -> Result<(Vec<u32>, ImageSpans<T>), String> {
    if sources.is_empty() {
        return Ok((ids, Vec::new()));
    }
    let placeholder = image_placeholder_token_id();
    let marker = bare_model::image_content_token_id();
    let mut expanded = Vec::with_capacity(ids.len());
    let mut images = Vec::new();
    let mut sources = sources.iter();
    for token in ids {
        if token == placeholder && expanded.last() == Some(&marker) {
            let src = sources.next().ok_or("image placeholder without an image")?;
            if src.starts_with("http://") || src.starts_with("https://") {
                return Err("remote image downloads are unavailable; supply a base64 image".into());
            }
            let (data, count) = encode(&load_image_source(src)?)?;
            images.push((expanded.len(), data, count));
            expanded.resize(expanded.len() + count, placeholder);
        } else {
            expanded.push(token);
        }
    }
    if sources.next().is_some() {
        return Err("request image was missing its prompt placeholder".into());
    }
    Ok((expanded, images))
}

impl InferenceBackend for BareBackend {
    fn validate_response_format(format: &ResponseFormat) -> Result<(), String> {
        response_schema(format).map(|_| ())
    }

    fn model_id(&self) -> &str {
        &self.model_id
    }

    fn listed_models(&self) -> Vec<bare_server::ServedModelInfo> {
        qwen4_cli::listed_lora_models(&self.model_id, &self.lora)
    }

    fn resolve_requested_model(&self, requested: Option<&str>) -> Result<String, String> {
        qwen4_cli::resolve_lora_request(&self.model_id, requested, &self.lora)
            .map(|(_, echoed)| echoed)
    }

    fn count_tokens(&mut self, params: &GenerateParams) -> Result<usize, String> {
        let ids = inkling_request_tokens(&self.tokenizer, params)?;
        let (expanded, _) = expand_request_images(ids, &params.image_urls, |bytes| {
            let (_, rows, cols) = bare_model::preprocess_image_bytes(bytes)?;
            Ok(((), rows * cols))
        })?;
        Ok(expanded.len())
    }

    fn generate_stream(
        &mut self,
        params: &GenerateParams,
        on_event: &mut dyn FnMut(StreamEvent) -> bool,
    ) -> Result<GenerateStats, String> {
        let t_request = Instant::now();
        let (active_lora, _) = qwen4_cli::resolve_lora_request(
            &self.model_id,
            params.requested_model.as_deref(),
            &self.lora,
        )?;
        let fp = activate_inkling_lora(&mut self.engine, &self.lora, active_lora.as_deref(), |_, _| {})?;
        self.prefix.set_active_adapter(fp, active_lora.as_deref());
        let ids = inkling_request_tokens(&self.tokenizer, params)?;
        if !params.image_urls.is_empty() && self.vision.is_none() {
            let config = self
                .engine
                .config()
                .vision_config
                .clone()
                .ok_or("model config.json has no vision_config")?;
            self.vision = Some(VisionEngine::load(&self.model_dir, config, &self.guard)?);
        }
        let (prompt_ids, images) = expand_request_images(ids, &params.image_urls, |bytes| {
            self.vision
                .as_ref()
                .ok_or("vision encoder unavailable")?
                .encode_image(self.engine.stream(), bytes)
        })?;
        let vis_spans: Vec<_> = images
            .iter()
            .map(|(pos, data, count)| (*pos, data.as_device_ptr(), *count))
            .collect();
        let prompt_tokens = prompt_ids.len();

        let visual = !vis_spans.is_empty();
        let mut pick = if params.choice_index > 0 {
            let reuse = self
                .prefix
                .restore_prompt(&mut self.engine, self.dspark.as_ref(), &prompt_ids, visual)?
                .unwrap_or(0);
            if reuse == 0 {
                self.engine.reset_caches()?;
            }
            bare_model::PrefixPick {
                reuse,
                restored_slot: None,
                evicted_slot: None,
                ssd_restored: false,
                ssd_spilled: false,
            }
        } else {
            self.prefix
                .prepare(&mut self.engine, self.dspark.as_mut(), &prompt_ids, visual)?
        };
        let reuse = pick.reuse;
        if reuse > 0 {
            match pick.restored_slot {
                Some(i) => eprintln!(
                    "[prefix-cache] restored slot {i}: reused {reuse} / {prompt_tokens} tokens"
                ),
                None => eprintln!("[prefix-cache] reused {reuse} / {prompt_tokens} tokens"),
            }
        } else if let Some(i) = pick.evicted_slot {
            eprintln!("[prefix-cache] miss: stored previous conversation in slot {i}");
        }
        let sampling = SamplingParams {
            temperature: params.temperature,
            top_p: params.top_p,
            seed: params.seed,
            stop: params.stop.clone(),
        };

        if !on_event(StreamEvent::Start {
            prompt_tokens,
            cached_tokens: reuse,
        }) {
            return Ok(GenerateStats {
                prompt_tokens,
                cached_tokens: reuse,
                ssd_spilled: pick.ssd_spilled,
                ssd_restored: pick.ssd_restored,
                ..Default::default()
            });
        }

        let mut prefilled = reuse;
        if !visual && params.choice_index == 0 && self.prefix.ssd_tier().is_some() {
            if let Some(boundary) = inkling_message_boundary(&self.tokenizer, params, &prompt_ids)?
            {
                if boundary >= prefilled && self.prefix.needs_checkpoint(&prompt_ids[..boundary]) {
                    if prefilled < boundary {
                        prefill_inkling_prefix(
                            &mut self.engine,
                            &mut self.dspark,
                            &prompt_ids[prefilled..boundary],
                            &[],
                        )?;
                        prefilled = boundary;
                    }
                    pick.ssd_spilled |= self
                        .prefix
                        .checkpoint_prefix(&self.engine, self.dspark.as_ref());
                }
            }
        }
        let checkpoint = prompt_tokens.saturating_sub(1);
        let save_prompt = params.choice_count > 1
            || (!visual && params.retain_prompt && self.prefix.retains_prefixes());
        if params.choice_index == 0 && save_prompt && checkpoint > 0 {
            if checkpoint > prefilled {
                prefill_inkling_prefix(
                    &mut self.engine,
                    &mut self.dspark,
                    &prompt_ids[prefilled..checkpoint],
                    &vis_spans,
                )?;
                prefilled = checkpoint;
            }
            let visual_tokens = visual.then_some(&prompt_ids[..checkpoint]);
            if let Err(e) =
                self.prefix
                    .save_prompt(&self.engine, self.dspark.as_ref(), visual_tokens)
            {
                if params.choice_count > 1 {
                    return Err(e);
                }
                eprintln!("[prefix-cache] could not save prompt for retry: {e}");
            }
        }
        let active_prompt = &prompt_ids[prefilled..];
        let active_visual = if prefilled > 0 {
            &[][..]
        } else {
            &vis_spans[..]
        };

        if let Some(schema) = response_schema(&params.response_format)? {
            let vocabulary = self
                .structured_vocab
                .get_or_init(|| TokenVocabulary::from_dir(&self.model_dir))
                .as_ref()
                .map_err(Clone::clone)?;
            let boundary =
                (prompt_ids.last() != Some(&TOK_CONTENT_TEXT)).then_some(TOK_CONTENT_TEXT);
            let stop_ids = [
                self.engine.config().eos_token_id,
                TOK_END_SAMPLING,
                TOK_END_MESSAGE,
            ];
            let mut sampler = StructuredSampler::new(
                &schema,
                vocabulary,
                boundary,
                &[TOK_CONTENT_THINKING, TOK_MSG_MODEL, TOK_END_MESSAGE],
                &stop_ids,
                params.seed,
            );
            let result = if let Some(drafter) = self.dspark.as_mut() {
                let mut ttft_ms = None;
                generate_speculative_structured_stream(
                    &mut self.engine,
                    drafter,
                    active_prompt,
                    &prompt_ids,
                    active_visual,
                    params.max_tokens,
                    self.draft_steps,
                    &sampling,
                    &mut sampler,
                    &mut |event| {
                        let event = match event {
                            StructuredEvent::Reasoning(text) if !text.is_empty() => {
                                StreamEvent::Reasoning(text)
                            }
                            StructuredEvent::Content(text) if !text.is_empty() => {
                                StreamEvent::Content(text)
                            }
                            _ => return true,
                        };
                        ttft_ms.get_or_insert_with(|| t_request.elapsed().as_secs_f64() * 1000.0);
                        on_event(event)
                    },
                )
                .map(|generated| GenerateStats {
                    prompt_tokens,
                    cached_tokens: reuse,
                    ssd_spilled: pick.ssd_spilled,
                    ssd_restored: pick.ssd_restored,
                    completion_tokens: generated.completion_tokens,
                    finish_reason: if generated.stopped { "stop" } else { "length" }.into(),
                    ttft_ms,
                    decode_tok_s: Some(generated.decode_tok_s),
                    accept_rate_pct: (generated.examined > 0)
                        .then(|| 100.0 * generated.accepted as f64 / generated.examined as f64),
                    mean_k: (generated.steps > 0)
                        .then(|| generated.drafted as f64 / generated.steps as f64),
                    prefix_cache_hit: Some(reuse > 0),
                })
            } else {
                (|| {
                    self.engine
                        .prefill_chunked(active_prompt, active_visual, |_, _, _, _| Ok(()))?;
                    let logits = self.engine.prefill_logits().to_vec();
                    decode_structured(
                        &mut self.engine,
                        Some(logits),
                        |engine, token| {
                            // Use the same target arithmetic as speculative verification.
                            engine.verify_block_argmax(&[token])?;
                            engine.commit_verified(1)?;
                            engine.record_committed_tokens(&[token], visual);
                            Ok(engine.logits_row_slice(0))
                        },
                        &mut sampler,
                        params,
                        prompt_tokens,
                        t_request,
                        on_event,
                    )
                    .map(|mut stats| {
                        stats.cached_tokens = reuse;
                        stats.ssd_spilled = pick.ssd_spilled;
                        stats.ssd_restored = pick.ssd_restored;
                        stats.prefix_cache_hit = Some(reuse > 0);
                        stats
                    })
                })()
            };
            if result.is_err() {
                self.engine.reset_caches()?;
            }
            return result;
        }

        let mut parser = InklingStreamParser::for_prompt(params.is_chat, &prompt_ids);
        let tokenizer = &self.tokenizer;
        let stops = &params.stop;
        let mut content_tail = String::new();
        let mut stopped_by_seq = false;
        let mut ttft_ms: Option<f64> = None;

        let mut handle_toks = |new_toks: &[u32]| -> bool {
            if ttft_ms.is_none() && !new_toks.is_empty() {
                ttft_ms = Some(t_request.elapsed().as_secs_f64() * 1000.0);
            }
            for &tok in new_toks {
                for ev in parser.push_token(tok, tokenizer) {
                    let mapped = match ev {
                        ParsedDelta::Reasoning(r) => StreamEvent::Reasoning(r),
                        ParsedDelta::Content(c) => {
                            if !stops.is_empty() {
                                content_tail.push_str(&c);
                                if let Some(cut) = find_stop_suffix(&content_tail, stops) {
                                    let keep_len = content_tail.len() - cut;
                                    let emit_part = if c.len() > keep_len {
                                        c[..c.len() - keep_len].to_string()
                                    } else {
                                        String::new()
                                    };
                                    stopped_by_seq = true;
                                    if !emit_part.is_empty()
                                        && !on_event(StreamEvent::Content(emit_part))
                                    {
                                        return false;
                                    }
                                    return false;
                                }
                                if content_tail.len() > 256 {
                                    let trim = content_tail.len() - 256;
                                    if content_tail.is_char_boundary(trim) {
                                        content_tail.drain(..trim);
                                    }
                                }
                            }
                            StreamEvent::Content(c)
                        }
                        ParsedDelta::ToolCall {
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
                    if !on_event(mapped) {
                        return false;
                    }
                }
                if stopped_by_seq {
                    return false;
                }
            }
            true
        };

        let (completion_tokens, decode_tok_s, accept_rate_pct, mean_k) =
            if let Some(dspark) = self.dspark.as_mut() {
                let gen = if sampling.is_greedy() {
                    generate_speculative_with_lookup_history(
                        &mut self.engine,
                        dspark,
                        active_prompt,
                        &prompt_ids,
                        active_visual,
                        params.max_tokens,
                        self.draft_steps,
                        &mut handle_toks,
                    )?
                } else {
                    generate_speculative_sampled_stream(
                        &mut self.engine,
                        dspark,
                        active_prompt,
                        active_visual,
                        params.max_tokens,
                        self.draft_steps,
                        &sampling,
                        &mut handle_toks,
                    )?
                };
                let spec = gen.steps > 0;
                (
                    gen.token_ids.len(),
                    gen.decode_tok_s,
                    spec.then_some(gen.accept_rate_pct),
                    spec.then_some(gen.mean_draft_steps),
                )
            } else {
                let gen = self.engine.generate_sampled_multimodal_stream(
                    active_prompt,
                    active_visual,
                    params.max_tokens,
                    &sampling,
                    &mut handle_toks,
                )?;
                (gen.token_ids.len(), gen.decode_tok_s, None, None)
            };

        let finish_reason = if parser.saw_tool_call {
            String::from("tool_calls")
        } else if completion_tokens >= params.max_tokens && !stopped_by_seq {
            String::from("length")
        } else {
            String::from("stop")
        };

        Ok(GenerateStats {
            prompt_tokens,
            cached_tokens: reuse,
            ssd_spilled: pick.ssd_spilled,
            ssd_restored: pick.ssd_restored,
            completion_tokens,
            finish_reason,
            ttft_ms,
            decode_tok_s: Some(decode_tok_s),
            accept_rate_pct,
            mean_k,
            prefix_cache_hit: Some(reuse > 0),
        })
    }
}

struct QwenServingBackend {
    prefix: bare_model::QwenPrefixCache,
    q: qwen_cli::LoadedQwen,
    model_id: String,
    vocabulary: TokenVocabulary,
    think_start: Option<u32>,
    think_end: Option<u32>,
    stop_ids: Vec<u32>,
}

impl InferenceBackend for QwenServingBackend {
    fn model_id(&self) -> &str {
        &self.model_id
    }

    fn validate_response_format(format: &ResponseFormat) -> Result<(), String> {
        response_schema(format).map(|_| ())
    }

    fn count_tokens(&mut self, params: &GenerateParams) -> Result<usize, String> {
        qwen_cli::request_tokens(&self.q, params).map(|tokens| tokens.len())
    }

    fn generate_stream(
        &mut self,
        params: &GenerateParams,
        on_event: &mut dyn FnMut(StreamEvent) -> bool,
    ) -> Result<GenerateStats, String> {
        let t_request = Instant::now();
        let prompt = qwen_cli::request_tokens(&self.q, params)?;
        let (pick, prefilled) =
            qwen_cli::prepare_prefix(&mut self.prefix, &mut self.q, &prompt, params)?;
        let reuse = pick.reuse;
        if !on_event(StreamEvent::Start {
            prompt_tokens: prompt.len(),
            cached_tokens: reuse,
        }) {
            return Ok(GenerateStats {
                prompt_tokens: prompt.len(),
                cached_tokens: reuse,
                ssd_spilled: pick.ssd_spilled,
                ssd_restored: pick.ssd_restored,
                ..Default::default()
            });
        }

        let mut in_think = params.is_chat && params.reasoning_effort > 0.0;
        if let Some(schema) = response_schema(&params.response_format)? {
            let boundary = if in_think {
                Some(
                    self.think_end
                        .ok_or("Qwen tokenizer does not define </think>")?,
                )
            } else {
                None
            };
            let controls: Vec<_> = self.think_start.into_iter().collect();
            let mut sampler = StructuredSampler::new(
                &schema,
                &self.vocabulary,
                boundary,
                &controls,
                &self.stop_ids,
                params.seed,
            );
            self.q.engine.prefill(&prompt[prefilled..])?;
            let mut stats = decode_structured(
                &mut self.q.engine,
                None,
                |engine, token| {
                    engine.decode_step(token)?;
                    Ok(engine.logits())
                },
                &mut sampler,
                params,
                prompt.len(),
                t_request,
                on_event,
            )?;
            stats.cached_tokens = reuse;
            stats.ssd_spilled = pick.ssd_spilled;
            stats.ssd_restored = pick.ssd_restored;
            stats.prefix_cache_hit = Some(reuse > 0);
            return Ok(stats);
        }

        let sampling = SamplingParams {
            temperature: params.temperature,
            top_p: params.top_p,
            seed: params.seed,
            stop: params.stop.clone(),
        };
        let mut utf8_tokens = Vec::new();
        let mut read = 0;
        let mut prefix = 0;
        let mut ttft_ms = None;
        let mut content = String::new();
        let mut content_started = false;
        let mut stopped = false;
        let tokenizer = &self.q.tokenizer;
        let generated = bare_model::generate_stream(
            &mut self.q.engine,
            &prompt[prefilled..],
            params.max_tokens,
            &sampling,
            &mut |tokens| {
                ttft_ms.get_or_insert_with(|| t_request.elapsed().as_secs_f64() * 1000.0);
                for &token in tokens {
                    if self.stop_ids.contains(&token) {
                        stopped = true;
                        return false;
                    }
                    if Some(token) == self.think_start {
                        in_think = true;
                        continue;
                    }
                    if Some(token) == self.think_end {
                        in_think = false;
                        continue;
                    }

                    utf8_tokens.push(token);
                    let prev = tokenizer
                        .decode(&utf8_tokens[prefix..read], false)
                        .unwrap_or_default();
                    let now = tokenizer
                        .decode(&utf8_tokens[prefix..], false)
                        .unwrap_or_default();
                    if now.ends_with('\u{FFFD}') {
                        continue;
                    }
                    let Some(delta) = now.get(prev.len()..).filter(|s| !s.is_empty()) else {
                        continue;
                    };
                    prefix = read;
                    read = utf8_tokens.len();
                    if in_think {
                        if !on_event(StreamEvent::Reasoning(delta.into())) {
                            return false;
                        }
                        continue;
                    }

                    let delta = if content_started {
                        delta
                    } else {
                        delta.trim_start_matches('\n')
                    };
                    if delta.is_empty() {
                        continue;
                    }
                    content_started = true;
                    if !params.stop.is_empty() {
                        content.push_str(delta);
                        if let Some(cut) = find_stop_suffix(&content, &params.stop) {
                            let emit = delta.len().saturating_sub(content.len() - cut);
                            if emit > 0 {
                                on_event(StreamEvent::Content(delta[..emit].into()));
                            }
                            stopped = true;
                            return false;
                        }
                    }
                    if !on_event(StreamEvent::Content(delta.into())) {
                        return false;
                    }
                }
                true
            },
        )?;
        let completion_tokens = generated.token_ids.len();
        let finish = if completion_tokens >= params.max_tokens && !stopped {
            "length"
        } else {
            "stop"
        };
        Ok(GenerateStats {
            prompt_tokens: prompt.len(),
            cached_tokens: reuse,
            ssd_spilled: pick.ssd_spilled,
            ssd_restored: pick.ssd_restored,
            completion_tokens,
            finish_reason: finish.into(),
            ttft_ms,
            decode_tok_s: Some(generated.decode_tok_s),
            prefix_cache_hit: Some(reuse > 0),
            ..Default::default()
        })
    }
}

fn run_qwen_serve(
    dir: &Path,
    opts: qwen_cli::QwenOpts,
    bind: &str,
    model_id: String,
    config: ServeConfig,
    prefix_slots: Option<usize>,
    ssd: Option<SsdCacheConfig>,
) -> Result<(), String> {
    let vocabulary = match TokenVocabulary::from_dir(dir) {
        Ok(vocabulary) => vocabulary,
        Err(e) => {
            eprintln!("structured output unavailable for this tokenizer: {e}");
            return qwen_cli::run_serve(dir, opts, bind, model_id, config, prefix_slots, ssd);
        }
    };
    let (q, prefix, total) = qwen_cli::load_for_serve(dir, opts, prefix_slots, ssd)?;
    let single = |text: &str| {
        let ids = q.tokenizer.encode(text, false).ok()?;
        (ids.len() == 1).then(|| ids[0])
    };
    let think_start = single("<think>");
    let think_end = single("</think>");
    let mut stop_ids = vec![q.engine.config().eos_token_id];
    stop_ids.extend(single("<|endoftext|>"));
    println!(
        "bare serve listening on http://{bind} (qwen3_moe, loaded in {:.1} ms, max_seq_len={}, prefix_slots={total}, auth={})",
        q.load_ms, q.engine.max_seq_len, config.api_key.is_some()
    );
    serve_http_with_config(
        bind,
        QwenServingBackend {
            prefix,
            q,
            model_id,
            vocabulary,
            think_start,
            think_end,
            stop_ids,
        },
        config,
    )
}

struct EngineOptions {
    max_seq_len: Option<usize>,
    ssd_dir: Option<PathBuf>,
    ssd_bytes: Option<u64>,
    exact_prefill: bool,
    fp8_dense: bool,
    draft_steps: usize,
    use_spec: bool,
    drafter_choice: DrafterChoice,
    mem_cfg: MemoryGuardConfig,
    shortlist_len: Option<usize>,
    no_shortlist: bool,
    lora_flags: qwen4_cli::LoraFlags,
}

impl Default for EngineOptions {
    fn default() -> Self {
        Self {
            max_seq_len: None,
            ssd_dir: None,
            ssd_bytes: None,
            exact_prefill: false,
            fp8_dense: false,
            draft_steps: DRAFT_STEPS_AUTO,
            use_spec: false,
            drafter_choice: DrafterChoice::Dspark,
            mem_cfg: MemoryGuardConfig::default(),
            shortlist_len: None,
            no_shortlist: false,
            lora_flags: qwen4_cli::LoraFlags::default(),
        }
    }
}

impl EngineOptions {
    fn shortlist_for_qwen4(&self) -> usize {
        self.shortlist_len
            .unwrap_or(qwen4_cli::DEFAULT_SHORTLIST_LEN)
    }

    fn shortlist_for_inkling(&self) -> usize {
        self.shortlist_len.unwrap_or(DEFAULT_INKLING_SHORTLIST_LEN)
    }

    fn parse_flag(&mut self, args: &[String], i: &mut usize) -> Result<bool, String> {
        let mut shortlist = ShortlistFlags {
            len: self.shortlist_len,
            disabled: self.no_shortlist,
        };
        if shortlist.parse_flag(args, i)? {
            self.shortlist_len = shortlist.len;
            self.no_shortlist = shortlist.disabled;
            return Ok(true);
        }
        if self.lora_flags.parse_flag(args, i)? {
            return Ok(true);
        }
        match args[*i].as_str() {
            "--max-seq-len" => {
                self.max_seq_len = Some(parse_u64_flag(args, i, "--max-seq-len")? as usize)
            }
            "--draft-steps" => self.draft_steps = parse_draft_steps_flag(args, i)?,
            "--exact-prefill" => self.exact_prefill = true,
            "--fp8-dense" => self.fp8_dense = true,
            "--drafter" => {
                self.drafter_choice = parse_drafter_flag(args, i)?;
                self.use_spec = true;
            }
            "--spec" => self.use_spec = true,
            "--ssd-cache-dir" => {
                self.ssd_dir = Some(PathBuf::from(parse_str_flag(args, i, "--ssd-cache-dir")?))
            }
            "--ssd-cache-gb" => {
                self.ssd_bytes = Some(parse_ssd_gib(&parse_str_flag(args, i, "--ssd-cache-gb")?)?)
            }
            "--max-mem-gb" => {
                self.mem_cfg.max_mem_bytes =
                    Some(parse_u64_flag(args, i, "--max-mem-gb")?.saturating_mul(GIB));
            }
            "--os-reserve-gb" => {
                self.mem_cfg.os_reserve_bytes =
                    Some(parse_u64_flag(args, i, "--os-reserve-gb")?.saturating_mul(GIB));
            }
            _ => return Ok(false),
        }
        Ok(true)
    }

    fn ssd_config(&self) -> Result<Option<SsdCacheConfig>, String> {
        if self.ssd_dir.is_none() && self.ssd_bytes.is_none() {
            return Ok(None);
        }
        let dir = self
            .ssd_dir
            .clone()
            .or_else(ssd_dir_from_env)
            .filter(|p| !p.as_os_str().is_empty())
            .ok_or(
                "SSD cache options require a directory from --ssd-cache-dir or BARE_SSD_CACHE_DIR",
            )?;
        Ok(Some(SsdCacheConfig::new(
            dir,
            self.ssd_bytes.unwrap_or_else(ssd_budget_from_env),
        )))
    }

    fn qwen_options(&self) -> qwen_cli::QwenOpts {
        qwen_cli::QwenOpts {
            max_seq_len: self.max_seq_len,
            prefill_chunk: None,
            exact_prefill: self.exact_prefill,
            fp8_lm_head: self.fp8_dense,
            mem_cfg: self.mem_cfg.clone(),
        }
    }
}

fn load_inkling_backend(
    dir: PathBuf,
    options: &EngineOptions,
    prefix_slots: Option<usize>,
    batch_lanes: usize,
    ssd: Option<SsdCacheConfig>,
) -> Result<(BareBackend, usize), String> {
    let cfg = InklingModelConfig::from_file(dir.join("config.json"))?;
    let quant = QuantConfig::from_file(dir.join("hf_quant_config.json"))?;
    let main_st = SafetensorsArchive::open(dir.join("model-00001-of-00001.safetensors"))?;
    let text_weights = InklingTextWeights::bind(&main_st, &cfg, &quant, ShardConfig::default())?;
    let tokenizer = BareTokenizer::from_dir(&dir)?;

    let guard = MemoryGuard::new(options.mem_cfg.clone());
    // Prefix-cache conversations retained (live + stored): auto-sized by memory profile.
    // When multi-lane batching is active, reserve memory for the 262K paged KV pool unless
    // `--prefix-slots` was explicitly requested.
    let prefix_slots = match prefix_slots {
        Some(n) => n,
        None if batch_lanes > 1 => 1,
        None => {
            let budget = guard
                .compute_budget(text_weights.total_bytes as u64)
                .map_err(|e| e.to_string())?;
            MemoryGuard::default_prefix_slots(&budget)
        }
    };
    let eff_max_seq_len = resolve_max_seq_len_for_copies(
        options.max_seq_len,
        &guard,
        text_weights.total_bytes as u64,
        options.use_spec,
        prefix_slots.max(1),
    )?;
    let dev = CudaDevice::get(0).map_err(|e| e.to_string())?;
    let ctx = CudaContext::primary(&dev).map_err(|e| e.to_string())?;
    let comm = Arc::new(NoopCommunicator);

    let mut engine = InklingEngine::new(
        ctx,
        &main_st,
        &text_weights,
        cfg.clone(),
        &guard,
        comm,
        eff_max_seq_len,
    )?;
    let lora_cfg = qwen4_cli::LoraCliConfig::build(&options.lora_flags, false)?;
    let _ = engine.load_lora_adapters(&lora_cfg.specs, lora_cfg.merge)?;
    if options.fp8_dense {
        engine.enable_fp8_dense(&guard)?;
    }

    engine.set_exact_prefill(options.exact_prefill);

    let mut dspark = if options.use_spec {
        Some(load_drafter(
            &options.drafter_choice,
            &dir,
            &cfg,
            &engine,
            &guard,
            eff_max_seq_len,
            options.shortlist_for_inkling(),
            options.no_shortlist,
        )?)
    } else {
        None
    };
    if let Some(drafter) = dspark.as_mut() {
        bare_model::prewarm_speculative_graphs(&mut engine, drafter, options.draft_steps)?;
    }

    let prefix =
        PrefixCache::new_with_ssd_config(prefix_slots, &engine, dspark.as_ref(), &guard, ssd)?;
    let mut backend = BareBackend {
        vision: None,
        dspark,
        engine,
        tokenizer,
        model_id: String::from("thinkingmachines/Inkling-2-Mini"),
        model_dir: dir,
        guard,
        draft_steps: options.draft_steps,
        prefix,
        structured_vocab: std::sync::OnceLock::new(),
        lora: lora_cfg.clone(),
    };
    if !lora_cfg.specs.is_empty() {
        let fp = activate_inkling_lora(
            &mut backend.engine,
            &lora_cfg,
            lora_cfg.default_name(),
            |fp, tag| backend.prefix.set_active_adapter(fp, tag),
        )?;
        eprintln!(
            "Inkling LoRA loaded: {} adapters (initial {})",
            lora_cfg.infos.len(),
            qwen4_cli::adapter_hex(&fp)
        );
    }
    Ok((backend, prefix_slots))
}

fn run_serve(args: &[String]) -> Result<(), String> {
    let mut model_dir: Option<PathBuf> = None;
    // Loopback unless the operator opts in to network exposure (--host or BARE_HOST).
    let mut host = env::var("BARE_HOST")
        .ok()
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| String::from("127.0.0.1"));
    let mut port: u64 = 8080;
    let mut serve_config = ServeConfig {
        api_key: env::var("BARE_API_KEY").ok().filter(|s| !s.is_empty()),
        cors_origin: env::var("BARE_CORS_ORIGIN").ok().filter(|s| !s.is_empty()),
        ..Default::default()
    };
    let mut prefix_slots: Option<usize> = None;
    let mut prefix_cache_ram_percent = None;
    let mut batch_lanes: usize = 1;

    let mut engine_options = EngineOptions::default();
    let mut i = 0;
    while i < args.len() {
        if engine_options.parse_flag(args, &mut i)? {
            i += 1;
            continue;
        }
        match args[i].as_str() {
            "--host" => host = parse_str_flag(args, &mut i, "--host")?,
            "--port" => port = parse_u64_flag(args, &mut i, "--port")?,
            "--prefix-slots" => {
                prefix_slots = if args.get(i + 1).is_some_and(|value| value == "auto") {
                    i += 1;
                    None
                } else {
                    Some(parse_u64_flag(args, &mut i, "--prefix-slots")? as usize)
                };
            }
            "--prefix-cache-ram-percent" => {
                let percent = parse_u64_flag(args, &mut i, "--prefix-cache-ram-percent")?;
                if percent > u64::from(qwen4_cli::DEFAULT_PREFIX_CACHE_RAM_PERCENT) {
                    return Err("--prefix-cache-ram-percent must be 0..=95".into());
                }
                prefix_cache_ram_percent = Some(percent as u8);
            }
            "--api-key" => serve_config.api_key = Some(parse_str_flag(args, &mut i, "--api-key")?),
            "--cors-origin" => serve_config.cors_origin = Some(parse_str_flag(args, &mut i, "--cors-origin")?),
            "--max-queue" => serve_config.max_queue = parse_u64_flag(args, &mut i, "--max-queue")? as usize,
            "--max-connections" => {
                serve_config.max_connections = parse_nonzero_usize_flag(args, &mut i, "--max-connections")?.get();
            }
            "--max-connections-per-ip" => {
                serve_config.max_connections_per_ip =
                    parse_nonzero_usize_flag(args, &mut i, "--max-connections-per-ip")?.get();
            }
            "--first-byte-timeout-ms" => {
                serve_config.first_byte_timeout =
                    Duration::from_millis(parse_u64_flag(args, &mut i, "--first-byte-timeout-ms")?);
            }
            "--body-grace-ms" => {
                serve_config.body_grace =
                    Duration::from_millis(parse_u64_flag(args, &mut i, "--body-grace-ms")?);
            }
            "--body-min-bytes-per-sec" => {
                serve_config.body_min_bytes_per_sec =
                    parse_nonzero_usize_flag(args, &mut i, "--body-min-bytes-per-sec")?;
            }
            "--batch-lanes" => {
                batch_lanes = parse_u64_flag(args, &mut i, "--batch-lanes")? as usize;
                if !(1..=MAX_LANES).contains(&batch_lanes) {
                    return Err(format!(
                        "--batch-lanes must be 1..={MAX_LANES}, got {batch_lanes}"
                    ));
                }
            }
            "-h" | "--help" => {
                println!(
                    "USAGE: bare serve <model_dir_or_hf_repo> [--host 127.0.0.1] [--port 8080] [--spec | --drafter <dflash2|dspark|path>] [--draft-steps auto|1..=7] [--fp8-dense] [--shortlist-len <N>] [--no-shortlist] [--batch-lanes 1..=8] [--max-seq-len <auto>] [--prefix-slots <auto|N>] [--exact-prefill] [--ssd-cache-dir <path>] [--ssd-cache-gb <float>] [--api-key <key>] [--cors-origin <origin>] [--max-queue 32] [--max-connections 256] [--max-connections-per-ip 32] [--first-byte-timeout-ms 5000] [--body-grace-ms 10000] [--body-min-bytes-per-sec 262144]"
                );
                println!("--host defaults to BARE_HOST, else 127.0.0.1; --api-key to BARE_API_KEY; --cors-origin to BARE_CORS_ORIGIN (unset: no CORS headers).");
                println!("SSD capacity defaults to 32.0 GiB. Flags override BARE_SSD_CACHE_DIR and BARE_SSD_CACHE_GB.");
                println!("--prefix-cache-ram-percent <0..=95> sets the paged Qwen4 RAM cache ceiling (default: 95% of available RAM after loading, subject to the OS reserve).");
                return Ok(());
            }
            other if !other.starts_with('-') && model_dir.is_none() => {
                model_dir = Some(PathBuf::from(other));
            }
            other => return Err(format!("unexpected argument for `bare serve`: {other}")),
        }
        i += 1;
    }

    let port = u16::try_from(port).map_err(|_| format!("--port must be 0..=65535, got {port}"))?;
    let bind_addr = bare_server::bind_address(&host, port);
    if let Some(warning) = bare_server::network_auth_warning(&host, port, &serve_config) {
        eprintln!("{warning}");
    }

    let ssd = engine_options.ssd_config()?;
    // Wave 2: multi-lane batching is LoRA-aware for both Inkling and Qwen4.
    batch_lanes = resolve_serve_batch_lanes(engine_options.lora_flags.specs.len(), batch_lanes);
    let model_spec =
        model_dir.ok_or_else(|| String::from("usage: bare serve <model_dir_or_hf_repo> ..."))?;
    let dir = resolve_model_dir(&model_spec.to_string_lossy(), engine_options.use_spec)?;
    let qwen4 = is_qwen4_dir(&dir);
    if prefix_cache_ram_percent.is_some() && (!qwen4 || batch_lanes == 1) {
        return Err("--prefix-cache-ram-percent requires Qwen4 multi-lane serving (--batch-lanes 2..=8)".into());
    }
    if qwen4 {
        let mut opts = qwen4_cli_opts(
            engine_options.fp8_dense,
            engine_options.use_spec,
            &engine_options.drafter_choice,
            engine_options.max_seq_len,
            batch_lanes,
            &engine_options.mem_cfg,
            None,
        );
        opts.draft_steps = engine_options.draft_steps;
        opts.shortlist_len = engine_options.shortlist_for_qwen4();
        opts.no_shortlist = engine_options.no_shortlist;
        opts.ssd_cache = ssd.clone();
        opts.lora_flags = engine_options.lora_flags.clone();
        let model_id = model_spec
            .to_string_lossy()
            .trim_end_matches('/')
            .to_string();
        if batch_lanes > 1 {
            if let Some(multi) = qwen4_cli::Qwen4MultiLaneServeBackend::load_http_multilane(
                &dir,
                model_id.clone(),
                &opts,
                prefix_cache_ram_percent.unwrap_or(qwen4_cli::DEFAULT_PREFIX_CACHE_RAM_PERCENT),
            )? {
                println!(
                    "bare serve listening on http://{bind_addr} (qwen4_moe multi-lane, batch_lanes={batch_lanes}, spec={}, shortlist={}, auth={})",
                    engine_options.use_spec,
                    if opts.no_shortlist { "off" } else { "on" },
                    serve_config.api_key.is_some()
                );
                return serve_http_with_config(&bind_addr, multi, serve_config);
            }
            if prefix_cache_ram_percent.is_some() {
                return Err("--prefix-cache-ram-percent requires the Qwen4 paged multi-lane backend".into());
            }
        }
        let (backend, max_seq_len) = qwen4_cli::load_http_serve_backend(&dir, model_id, &opts)?;
        println!(
            "bare serve listening on http://{bind_addr} (qwen4_moe, max_seq_len={max_seq_len}, spec={}, shortlist={}, auth={})",
            engine_options.use_spec,
            if opts.no_shortlist { "off" } else { "on" },
            serve_config.api_key.is_some()
        );
        return serve_http_with_config(&bind_addr, backend, serve_config);
    }
    if ModelKind::detect(&dir)? == ModelKind::Qwen3Moe {
        warn_no_spec(engine_options.use_spec, engine_options.draft_steps);
        let opts = engine_options.qwen_options();
        let model_id = model_spec
            .to_string_lossy()
            .trim_end_matches('/')
            .to_string();
        return run_qwen_serve(
            &dir,
            opts,
            &bind_addr,
            model_id,
            serve_config,
            prefix_slots,
            ssd,
        );
    }
    let t_load = Instant::now();

    let (backend, prefix_slots) =
        load_inkling_backend(dir, &engine_options, prefix_slots, batch_lanes, ssd)?;
    let use_spec = engine_options.use_spec;
    let draft_steps = engine_options.draft_steps;
    let eff_max_seq_len = backend.engine.max_seq_len;
    let batch = if batch_lanes > 1 {
        Some(InklingBatchEngine::new(
            &backend.engine,
            &backend.guard,
            batch_lanes,
            DEFAULT_POOL_TOKENS,
        )?)
    } else {
        None
    };
    let load_ms = t_load.elapsed().as_secs_f64() * 1000.0;
    if let Some(ref b) = batch {
        println!(
            "bare serve listening on http://{bind_addr} (loaded in {load_ms:.1} ms, batch_lanes={batch_lanes}, paged_kv_pool={} tok ({:.2} GiB), spec={use_spec}, K={}, max_seq_len={eff_max_seq_len}, prefix_slots={prefix_slots}, auth={})",
            b.pool().capacity_tokens(),
            b.pool().bytes() as f64 / GIB as f64,
            format_draft_steps(draft_steps),
            serve_config.api_key.is_some()
        );
    } else {
        println!(
            "bare serve listening on http://{bind_addr} (loaded in {load_ms:.1} ms, spec={use_spec}, K={}, max_seq_len={eff_max_seq_len}, prefix_slots={prefix_slots}, auth={})",
            format_draft_steps(draft_steps),
            serve_config.api_key.is_some()
        );
    }

    if let Some(batch) = batch {
        serve_http_with_config(
            &bind_addr,
            MultiLaneBareBackend {
                inner: backend,
                batch,
                max_lanes: batch_lanes,
            },
            serve_config,
        )
    } else {
        serve_http_with_config(&bind_addr, backend, serve_config)
    }
}

fn parse_nonzero_usize_flag(args: &[String], i: &mut usize, flag: &str) -> Result<NonZeroUsize, String> {
    parse_str_flag(args, i, flag)?
        .parse()
        .map_err(|_| format!("{flag} must be a positive integer"))
}

fn parse_ssd_gib(value: &str) -> Result<u64, String> {
    let bytes = value.parse::<f64>().unwrap_or(f64::NAN) * GIB as f64;
    if !(1.0..u64::MAX as f64).contains(&bytes) {
        return Err(format!(
            "--ssd-cache-gb requires a positive finite GiB value, got {value}"
        ));
    }
    Ok(bytes as u64)
}

fn ssd_dir_from_env() -> Option<PathBuf> {
    env::var_os("BARE_SSD_CACHE_DIR")
        .filter(|p| !p.is_empty())
        .map(PathBuf::from)
}

fn ssd_budget_from_env() -> u64 {
    env::var("BARE_SSD_CACHE_GB")
        .ok()
        .and_then(|value| parse_ssd_gib(value.trim()).ok())
        .unwrap_or(32 * GIB)
}

const SSD_MAGIC: &[u8; 8] = b"BARESSD1";

fn cache_command(args: &[String], out: &mut impl std::io::Write) -> Result<(), String> {
    use std::io::Read;
    let usage =
        "USAGE: bare cache <status|clear|prune> [--dir <path>] [--keep-fingerprint <32-hex>]";
    let action = match args.first().map(String::as_str) {
        Some("status") => "status",
        Some("clear") => "clear",
        Some("prune") => "prune",
        Some("--help" | "-h") => {
            writeln!(out, "{usage}").map_err(|e| e.to_string())?;
            return Ok(());
        }
        _ => return Err(usage.into()),
    };
    let mut dir: Option<PathBuf> = None;
    let mut keep: Option<String> = None;
    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--dir" => {
                let value = args
                    .get(i + 1)
                    .filter(|v| !v.is_empty())
                    .ok_or("missing value for --dir")?;
                dir = Some(PathBuf::from(value));
                i += 1;
            }
            "--keep-fingerprint" if action == "prune" => {
                let value = args
                    .get(i + 1)
                    .ok_or("missing value for --keep-fingerprint")?;
                keep = Some(ssd_cache::normalize_fingerprint_hex(value)?);
                i += 1;
            }
            other => return Err(format!("unknown option for `bare cache {action}`: {other}")),
        }
        i += 1;
    }
    let dir = dir
        .or_else(ssd_dir_from_env)
        .ok_or("set BARE_SSD_CACHE_DIR or supply --dir")?;

    if action == "prune" {
        let report = ssd_cache::prune_dir(&dir, keep.as_deref())?;
        writeln!(
            out,
            "Pruned {} invalid + {} foreign entries, kept {} valid, freed {} bytes ({:.3} GiB)",
            report.removed_invalid,
            report.removed_foreign,
            report.valid_kept,
            report.bytes_freed,
            report.bytes_freed as f64 / GIB as f64
        )
        .map_err(|e| e.to_string())?;
        return Ok(());
    }

    let entries = match fs::read_dir(&dir) {
        Ok(entries) => entries
            .collect::<Result<Vec<_>, _>>()
            .map_err(|e| e.to_string())?,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound && action == "status" => Vec::new(),
        Err(e) => return Err(format!("{}: {e}", dir.display())),
    };
    let mut entries = entries;
    entries.sort_by_key(|entry| entry.file_name());
    let (mut count, mut invalid, mut bytes, mut tokens) = (0u64, 0u64, 0u64, 0u64);
    let mut fingerprints: Vec<(String, (u64, u64, u64))> = Vec::new();
    for entry in entries {
        let path = entry.path();
        if path.extension().and_then(|s| s.to_str()) != Some("bssd")
            || !entry.file_type().map_err(|e| e.to_string())?.is_file()
        {
            continue;
        }
        let meta = fs::metadata(&path).map_err(|e| format!("{}: {e}", path.display()))?;
        if action == "clear" {
            let mut file = fs::File::open(&path).map_err(|e| format!("{}: {e}", path.display()))?;
            let mut magic = [0u8; 8];
            if file.read_exact(&mut magic).is_ok() && &magic == SSD_MAGIC {
                fs::remove_file(&path).map_err(|e| format!("{}: {e}", path.display()))?;
                count += 1;
                bytes += meta.len();
            }
            continue;
        }
        bytes += meta.len();
        let detail = match ssd_cache::inspect_entry(&path) {
            Ok(header) => {
                let n = header.n_tokens as u64;
                tokens += n;
                count += 1;
                let hex = ssd_cache::fingerprint_hex(header.fingerprint);
                match fingerprints.iter_mut().find(|(k, _)| *k == hex) {
                    Some((_, slot)) => {
                        slot.0 += 1;
                        slot.1 += n;
                        slot.2 += meta.len();
                    }
                    None => fingerprints.push((hex, (1, n, meta.len()))),
                }
                format!("{n} tokens")
            }
            Err(e) => {
                invalid += 1;
                format!("invalid ({e})")
            }
        };
        let age = meta
            .modified()
            .ok()
            .and_then(|time| time.elapsed().ok())
            .map_or_else(|| "unknown".into(), |age| format!("{}s", age.as_secs()));
        writeln!(
            out,
            "{}  {detail}  {} bytes  age {age}",
            entry.file_name().to_string_lossy(),
            meta.len()
        )
        .map_err(|e| e.to_string())?;
    }
    if action == "clear" {
        writeln!(out, "Cleared {count} entries, freed {bytes} bytes").map_err(|e| e.to_string())?;
    } else {
        if !fingerprints.is_empty() {
            fingerprints.sort_by(|a, b| b.1 .2.cmp(&a.1 .2).then_with(|| a.0.cmp(&b.0)));
            writeln!(out, "fingerprints:").map_err(|e| e.to_string())?;
            for (hex, (entries, tokens, bytes)) in &fingerprints {
                writeln!(
                    out,
                    "  {hex}  {entries} entries, {tokens} tokens, {bytes} bytes"
                )
                .map_err(|e| e.to_string())?;
            }
        }
        let cap = fs::read_to_string(dir.join(SSD_LIMIT_FILE))
            .ok()
            .and_then(|text| text.trim().parse::<u64>().ok())
            .filter(|&n| n > 0)
            .unwrap_or_else(ssd_budget_from_env);
        writeln!(out, "{count} entries, {invalid} invalid, {tokens} tokens, {bytes} bytes ({:.3} / {:.3} GiB)",
            bytes as f64 / GIB as f64, cap as f64 / GIB as f64).map_err(|e| e.to_string())?;
    }
    Ok(())
}

fn main() -> ExitCode {
    let args: Vec<String> = env::args().skip(1).collect();
    if args.is_empty() {
        print_help();
        return ExitCode::SUCCESS;
    }

    match args[0].as_str() {
        "-h" | "--help" | "help" => {
            print_help();
            ExitCode::SUCCESS
        }
        "-V" | "--version" => {
            println!("bare {VERSION}");
            ExitCode::SUCCESS
        }
        "diag" => match run_diag(&args[1..]) {
            Ok(()) => ExitCode::SUCCESS,
            Err(e) => {
                eprintln!("error: {e}");
                ExitCode::FAILURE
            }
        },
        "inspect" => match run_inspect(&args[1..]) {
            Ok(()) => ExitCode::SUCCESS,
            Err(e) => {
                eprintln!("error: {e}");
                ExitCode::FAILURE
            }
        },
        "run" => {
            let _ = bare_runtime::affinity::pin_current_thread_to_p_cores();
            match run_inference(&args[1..]) {
                Ok(()) => ExitCode::SUCCESS,
                Err(e) => {
                    eprintln!("error: {e}");
                    ExitCode::FAILURE
                }
            }
        }
        "bench" => {
            let _ = bare_runtime::affinity::pin_current_thread_to_p_cores();
            match run_bench(&args[1..]) {
                Ok(()) => ExitCode::SUCCESS,
                Err(e) => {
                    eprintln!("error: {e}");
                    ExitCode::FAILURE
                }
            }
        }
        "cache" => match cache_command(&args[1..], &mut std::io::stdout().lock()) {
            Ok(()) => ExitCode::SUCCESS,
            Err(e) => {
                eprintln!("error: {e}");
                ExitCode::FAILURE
            }
        },
        "chat" => {
            let _ = bare_runtime::affinity::pin_current_thread_to_p_cores();
            match chat_cli::run(&args[1..]) {
                Ok(()) => ExitCode::SUCCESS,
                Err(e) => {
                    eprintln!("error: {e}");
                    ExitCode::FAILURE
                }
            }
        }
        "serve" => {
            let _ = bare_runtime::affinity::pin_current_thread_to_p_cores();
            match run_serve(&args[1..]) {
                Ok(()) => ExitCode::SUCCESS,
                Err(e) => {
                    eprintln!("error: {e}");
                    ExitCode::FAILURE
                }
            }
        }
        other => {
            eprintln!("error: unknown command '{other}'\n");
            print_help();
            ExitCode::FAILURE
        }
    }
}

#[cfg(test)]
mod cache_tests {
    use super::*;
    use bare_model::prefix_cache::ssd_cache::{checksum, fingerprint_hex, SsdFingerprint};

    #[test]
    fn status_and_clear_validate_and_scope_ssd_files() {
        let dir = env::temp_dir().join(format!(
            "bare-cache-cli-{}-{:?}",
            std::process::id(),
            std::thread::current().id()
        ));
        fs::create_dir(&dir).unwrap();
        struct Cleanup(PathBuf);
        impl Drop for Cleanup {
            fn drop(&mut self) {
                let _ = fs::remove_dir_all(&self.0);
            }
        }
        let _cleanup = Cleanup(dir.clone());
        let mut file = vec![0u8; 8192];
        file[..8].copy_from_slice(SSD_MAGIC);
        file[8..12].copy_from_slice(&1u32.to_le_bytes());
        file[12..16].copy_from_slice(&104u32.to_le_bytes());
        file[40..48].copy_from_slice(&2u64.to_le_bytes());
        file[48..56].copy_from_slice(&2u64.to_le_bytes());
        file[56..64].copy_from_slice(&64u64.to_le_bytes());
        file[96..104].copy_from_slice(&0x1020304u64.to_le_bytes());
        let token_sum = checksum(&file[96..104]);
        file[72..80].copy_from_slice(&token_sum.to_le_bytes());
        let header_sum = checksum(&file[..80]);
        file[80..88].copy_from_slice(&header_sum.to_le_bytes());
        fs::write(dir.join("valid.bssd"), &file).unwrap();
        file[96] ^= 1;
        fs::write(dir.join("corrupt.bssd"), &file).unwrap();
        fs::write(dir.join("unrelated.bssd"), b"not a cache").unwrap();
        fs::write(dir.join("live.bssd.tmp"), &file).unwrap();
        fs::write(dir.join(SSD_LIMIT_FILE), (3 * GIB).to_string()).unwrap();
        #[cfg(unix)]
        std::os::unix::fs::symlink(dir.join("valid.bssd"), dir.join("symlink.bssd")).unwrap();

        let run = |action: &str| {
            let mut output = Vec::new();
            cache_command(
                &[action.into(), "--dir".into(), dir.to_string_lossy().into()],
                &mut output,
            )
            .unwrap();
            String::from_utf8(output).unwrap()
        };
        let status = run("status");
        assert!(status.contains("valid.bssd  2 tokens  8192 bytes  age"));
        assert!(status.contains("corrupt.bssd  invalid") && !status.contains("symlink"));
        assert!(status.contains("1 entries, 2 invalid, 2 tokens"));
        assert!(status.contains("/ 3.000 GiB"));
        assert_eq!(run("clear"), "Cleared 2 entries, freed 16384 bytes\n");
        assert!(dir.join("live.bssd.tmp").exists() && dir.join("unrelated.bssd").exists());
        #[cfg(unix)]
        assert!(fs::symlink_metadata(dir.join("symlink.bssd"))
            .unwrap()
            .file_type()
            .is_symlink());
        assert!(run("status").contains("0 entries, 1 invalid, 0 tokens"));
        assert_eq!(parse_ssd_gib("1.25").unwrap(), GIB + GIB / 4);
        assert!(parse_ssd_gib("NaN").is_err() && parse_ssd_gib("-1").is_err());
    }

    fn write_valid(path: &PathBuf, model: u64, tokens: &[u32]) {
        let payload = 64usize;
        let header = 4096usize;
        let mut file = vec![0u8; header + 4096];
        let n = tokens.len() as u64;
        let header_len = (96 + 4 * tokens.len()) as u32;
        file[..8].copy_from_slice(SSD_MAGIC);
        file[8..12].copy_from_slice(&1u32.to_le_bytes());
        file[12..16].copy_from_slice(&header_len.to_le_bytes());
        file[16..24].copy_from_slice(&model.to_le_bytes());
        file[24..32].copy_from_slice(&8u64.to_le_bytes());
        file[32..40].copy_from_slice(&9u64.to_le_bytes());
        file[40..48].copy_from_slice(&n.to_le_bytes());
        file[48..56].copy_from_slice(&n.to_le_bytes());
        file[56..64].copy_from_slice(&(payload as u64).to_le_bytes());
        for (i, t) in tokens.iter().enumerate() {
            file[96 + 4 * i..96 + 4 * i + 4].copy_from_slice(&t.to_le_bytes());
        }
        let token_sum = checksum(&file[96..96 + 4 * tokens.len()]);
        file[72..80].copy_from_slice(&token_sum.to_le_bytes());
        let header_sum = checksum(&file[..80]);
        file[80..88].copy_from_slice(&header_sum.to_le_bytes());
        fs::write(path, &file).unwrap();
    }

    #[test]
    fn prune_removes_invalid_then_foreign_fingerprints() {
        let dir = env::temp_dir().join(format!(
            "bare-cache-prune-{}-{:?}",
            std::process::id(),
            std::thread::current().id()
        ));
        fs::create_dir(&dir).unwrap();
        struct Cleanup(PathBuf);
        impl Drop for Cleanup {
            fn drop(&mut self) {
                let _ = fs::remove_dir_all(&self.0);
            }
        }
        let _cleanup = Cleanup(dir.clone());
        fs::write(dir.join("corrupt.bssd"), b"not a cache").unwrap();
        fs::write(dir.join("notes.txt"), b"keep me").unwrap();
        fs::write(dir.join("live.bssd.tmp"), b"scratch").unwrap();

        let prune = |keep: Option<&str>| {
            let mut args = vec![
                String::from("prune"),
                String::from("--dir"),
                dir.to_string_lossy().into_owned(),
            ];
            if let Some(hex) = keep {
                args.push(String::from("--keep-fingerprint"));
                args.push(hex.to_string());
            }
            let mut output = Vec::new();
            cache_command(&args, &mut output).unwrap();
            String::from_utf8(output).unwrap()
        };
        let out = prune(None);
        assert!(
            out.contains("Pruned 1 invalid + 0 foreign entries, kept 0 valid"),
            "{out}"
        );
        assert!(!dir.join("corrupt.bssd").exists());
        assert!(dir.join("notes.txt").exists() && dir.join("live.bssd.tmp").exists());

        write_valid(&dir.join("a.bssd"), 7, &[1, 2, 3]);
        write_valid(&dir.join("b.bssd"), 11, &[4, 5]);
        let hex_a = fingerprint_hex(SsdFingerprint {
            model: 7,
            geometry: 8,
            quant: 9,
        });
        let out = prune(Some(&hex_a));
        assert!(
            out.contains("Pruned 0 invalid + 1 foreign entries, kept 1 valid"),
            "{out}"
        );
        assert!(dir.join("a.bssd").exists());
        assert!(!dir.join("b.bssd").exists());

        // Status groups the surviving entry under its 32-char fingerprint.
        let mut status = Vec::new();
        cache_command(
            &[
                String::from("status"),
                String::from("--dir"),
                dir.to_string_lossy().into_owned(),
            ],
            &mut status,
        )
        .unwrap();
        let status = String::from_utf8(status).unwrap();
        assert!(status.contains(&hex_a), "{status}");
        assert!(
            status.contains("1 entries, 0 invalid, 3 tokens"),
            "{status}"
        );
        let mut output = Vec::new();
        assert!(cache_command(
            &[
                String::from("prune"),
                String::from("--dir"),
                dir.to_string_lossy().into_owned(),
                String::from("--keep-fingerprint"),
                String::from("not-hex"),
            ],
            &mut output,
        )
        .is_err());
    }
}

#[cfg(test)]
mod inkling_cli_tests {
    use super::*;

    #[test]
    fn shortlist_ids_cover_live_inkling_tokenizer() {
        let dir = env::var_os("BARE_INKLING_REFERENCE_DIR")
            .map(PathBuf::from)
            .unwrap_or_else(|| PathBuf::from(
                "/home/decapostos/.cache/huggingface/hub/models--thinkingmachines--Inkling-2-Mini/snapshots/fcd43a4241eb71e9f56f5f4d4bb125438cc613d9",
            ));
        if !dir.join("tokenizer.json").is_file() {
            eprintln!("set BARE_INKLING_REFERENCE_DIR to run the live shortlist coverage test");
            return;
        }
        let vocab: usize = 200_058;
        let sl = DraftShortlist::for_inkling(&dir, qwen4_cli::DEFAULT_SHORTLIST_LEN).unwrap();
        let ids = sl.token_ids();
        assert_eq!(ids.len(), qwen4_cli::DEFAULT_SHORTLIST_LEN);
        assert!(ids.windows(2).all(|pair| pair[0] < pair[1]));
        assert!(ids.iter().all(|&id| (id as usize) < vocab));
        // All 256 raw byte tokens and all 15 protocol tokens survive the cap.
        for byte in 0..=255u32 {
            assert!(
                ids.binary_search(&byte).is_ok(),
                "missing byte token {byte}"
            );
        }
        let protocol = [
            199_999, 200_000, 200_001, 200_002, 200_003, 200_004, 200_005, 200_006, 200_008,
            200_010, 200_022, 200_024, 200_028, 200_049, 200_057,
        ];
        for id in protocol {
            assert!(
                ids.binary_search(&id).is_ok(),
                "missing protocol token {id}"
            );
        }
        assert!(
            DraftShortlist::for_inkling(&dir, 256)
                .unwrap()
                .token_ids()
                .len()
                <= 256
        );
    }

    #[test]
    fn cli_flags_parse_for_run_bench_chat_and_serve() {
        // run / bench share ShortlistFlags.
        let args: Vec<String> = ["--shortlist-len", "1024", "--no-shortlist"]
            .iter()
            .map(|s| (*s).into())
            .collect();
        let mut flags = ShortlistFlags::default();
        let mut i = 0;
        assert!(flags.parse_flag(&args, &mut i).unwrap());
        i += 1;
        assert!(flags.parse_flag(&args, &mut i).unwrap());
        assert_eq!(
            flags,
            ShortlistFlags {
                len: Some(1024),
                disabled: true
            }
        );
        assert_eq!(
            (
                ShortlistFlags::default().for_qwen4(),
                ShortlistFlags::default().for_inkling()
            ),
            (
                qwen4_cli::DEFAULT_SHORTLIST_LEN,
                DEFAULT_INKLING_SHORTLIST_LEN
            )
        );
        let bad: Vec<String> = ["--shortlist-len", "nope"]
            .iter()
            .map(|s| (*s).into())
            .collect();
        let mut i = 0;
        assert!(flags.parse_flag(&bad, &mut i).is_err());

        // chat / serve share EngineOptions::parse_flag.
        let mut engine = EngineOptions::default();
        assert_eq!(
            (engine.shortlist_for_qwen4(), engine.shortlist_for_inkling()),
            (
                qwen4_cli::DEFAULT_SHORTLIST_LEN,
                DEFAULT_INKLING_SHORTLIST_LEN
            )
        );
        let mut i = 0;
        assert!(engine.parse_flag(&args, &mut i).unwrap());
        i += 1;
        assert!(engine.parse_flag(&args, &mut i).unwrap());
        assert_eq!(
            (engine.shortlist_len, engine.no_shortlist),
            (Some(1024), true)
        );
        let mut i = 0;
        assert!(engine.parse_flag(&bad, &mut i).is_err());

        // bench timing flags are parsed in one place.
        let timing: Vec<String> = ["--warmup", "2", "--iters", "4"]
            .iter()
            .map(|s| (*s).into())
            .collect();
        let (mut warmup, mut iters) = (0, 1);
        let mut i = 0;
        assert!(parse_bench_timing_flag(&timing, &mut i, &mut warmup, &mut iters).unwrap());
        i += 1;
        assert!(parse_bench_timing_flag(&timing, &mut i, &mut warmup, &mut iters).unwrap());
        assert_eq!((warmup, iters), (2, 4));
        let bad: Vec<String> = ["--iters", "nope"].iter().map(|s| (*s).into()).collect();
        let mut i = 0;
        assert!(parse_bench_timing_flag(&bad, &mut i, &mut warmup, &mut iters).is_err());

        // Each command's argument loop actually recognizes the flags (it fails
        // while parsing the value, before touching the GPU or any model file).
        assert!(run_inference(&["--shortlist-len".into()])
            .unwrap_err()
            .contains("missing value for --shortlist-len"));
        assert!(run_bench(&["--warmup".into()])
            .unwrap_err()
            .contains("missing value for --warmup"));
        assert!(run_bench(&["--iters".into()])
            .unwrap_err()
            .contains("missing value for --iters"));
        assert!(run_bench(&["--verify-baseline".into()])
            .unwrap_err()
            .contains("usage: bare bench"));
        assert!(run_serve(&["--no-shortlist".into()])
            .unwrap_err()
            .contains("usage: bare serve"));
        assert!(crate::chat_cli::run(&["--shortlist-len".into()])
            .unwrap_err()
            .contains("missing value for --shortlist-len"));
    }

    #[test]
    fn fnv1a_tokens_is_order_sensitive_and_stable() {
        assert_eq!(fnv1a_tokens(&[1, 2, 3]), fnv1a_tokens(&[1, 2, 3]));
        assert_ne!(fnv1a_tokens(&[1, 2, 3]), fnv1a_tokens(&[3, 2, 1]));
        assert_eq!(fnv1a_tokens(&[]), 0xcbf2_9ce4_8422_2325);
    }

    #[test]
    fn serve_accepts_multilane_lora_without_clamping() {
        assert_eq!(resolve_serve_batch_lanes(2, 4), 4);
        let args = [
            "--batch-lanes", "4", "--lora", "a=/tmp/a", "--lora", "b=/tmp/b",
        ]
        .map(String::from);
        let mut options = EngineOptions::default();
        let mut i = 0;
        while i < args.len() {
            if args[i] == "--batch-lanes" {
                assert_eq!(args[i + 1], "4");
                i += 2;
            } else {
                // parse_flag advances `i` onto the value; skip it to the next flag.
                assert!(options.parse_flag(&args, &mut i).unwrap());
                i += 1;
            }
        }
        assert_eq!(options.lora_flags.specs.len(), 2);
        assert!(run_serve(&["--batch-lanes".into(), "9".into()]).is_err());
    }

    #[test]
    fn serve_accepts_prefix_cache_ram_percent_from_zero_to_ninety_five() {
        for percent in ["0", "50", "95"] {
            let args = ["--prefix-cache-ram-percent", percent, "--help"].map(String::from);
            assert!(run_serve(&args).is_ok(), "{percent}%");
        }
        let args = ["--prefix-cache-ram-percent", "96", "--help"].map(String::from);
        assert!(run_serve(&args).unwrap_err().contains("0..=95"));
    }

    #[test]
    fn lora_flags_parse_for_inspect_run_bench_chat_and_serve() {
        let flags = [
            "--lora", "a=/tmp/a", "--lora", "b=/tmp/b", "--default-lora", "b",
            "--lora-scale", "2", "--lora-merge",
        ]
        .map(String::from);
        // inspect / run / bench parse the same flag struct directly.
        let mut parsed = qwen4_cli::LoraFlags::default();
        let mut i = 0;
        while i < flags.len() {
            assert!(parsed.parse_flag(&flags, &mut i).unwrap());
            i += 1;
        }
        assert_eq!(parsed.specs.len(), 2);
        assert_eq!(parsed.default.as_deref(), Some("b"));
        assert_eq!(parsed.scale, Some(2.0));
        assert!(parsed.merge);
        // serve / standalone chat parse through EngineOptions.
        let mut options = EngineOptions::default();
        let mut i = 0;
        while i < flags.len() {
            assert!(options.parse_flag(&flags, &mut i).unwrap());
            i += 1;
        }
        assert_eq!(options.lora_flags, parsed);
        // Missing values are rejected without touching the GPU.
        assert!(run_inspect(&["--lora".into()]).is_err());
        assert!(run_inference(&["--default-lora".into()]).is_err());
        assert!(run_bench(&["--lora-scale".into()]).is_err());
        assert!(run_serve(&["--lora".into()]).is_err());
        assert!(crate::chat_cli::run(&["--lora".into()]).is_err());
    }
}
