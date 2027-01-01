use std::collections::VecDeque;
use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::atomic::{AtomicU64, AtomicUsize};
use std::sync::Arc;
use std::num::NonZeroUsize;
use std::time::{Duration, Instant};

use bare_cuda::{CudaContext, CudaDevice, DeviceBuffer};
use bare_model::prefix_cache::{ssd_cache, ssd_cache::SsdCacheConfig, SSD_LIMIT_FILE};
use bare_model::structured::{Schema, StructuredEvent, StructuredSampler, TokenVocabulary};
use bare_model::xray::Tap;
use bare_model::AdapterFingerprint;
use bare_model::ExecMode;
use bare_model::tokenizer::{
    history_before_last_input, render_chat_history, strict_token_prefix, TOK_CONTENT_TEXT,
    TOK_CONTENT_THINKING, TOK_END_MESSAGE, TOK_END_SAMPLING, TOK_MSG_MODEL,
};
use bare_model::{
    format_chat_prompt, generate_speculative_sampled_stream,
    generate_speculative_structured_stream, generate_speculative_with_lookup_history,
    image_placeholder_token_id, is_qwen4_dir, load_image_source, parse_reasoning_effort_str,
    reject_multimodal_inputs, render_chat_prompt, BareModelEngine, BareTokenizer, DFlash2Engine,
    DraftShortlist, DsparkEngine, DsparkWeights, GenOutput, InklingBatchEngine, InklingEngine,
    InklingModelConfig, InklingStreamParser, InklingTextWeights, ModelKind, ParsedDelta,
    PrefixCache, QuantConfig, Qwen4Config, Qwen4DrafterInspect, Qwen4Inspect, SafetensorsArchive,
    SamplingParams, ShardConfig, SpecDrafter, VisionEngine, DEFAULT_POOL_TOKENS, DRAFT_STEPS_AUTO,
    MAX_LANES, MAX_PREFILL_B,
};
use bare_model::{
    inkling2_v2::{Inkling2CompatIdentity, Inkling2HybridAdapter},
    prefix_cache::ssd_cache::{
        format::{quant_flags, ExecModeWire, SamplerWire},
        page_state::PageMetaTable,
        v2_store::HybridPageSource,
        SsdStateSource,
    },
};
use bare_runtime::comm::NoopCommunicator;
use bare_runtime::diag::run_system_diag;
use bare_runtime::mem_guard::{MemoryGuard, MemoryGuardConfig, GIB, MIB};
use bare_server::checkpoints::{
    CheckpointError, CheckpointSelectorDto, CheckpointSummaryDto, RestoreCheckpointRequest,
    RestoreCheckpointResponse, SaveCheckpointRequest, SaveCheckpointResponse, VerifyCheckpointResponse,
};
use bare_server::{
    serve_http_with_config, BatchInferenceBackend, BatchRequest, GenerateParams, GenerateStats,
    InferenceBackend, ResponseFormat, SamplingDefaults, ServeConfig, StreamEvent,
};

mod bench_cli;
mod chat_cli;
mod monitor_cli;
mod muse_glimmer_cli;
mod nemochonk_cli;
mod qwen4_cli;
mod model_cache;
use xray_tap::Tracer;
use model_cache::{download_hf_file, hf_hub_dir, resolve_model_dir};
mod qwen_cli;
mod qwen35_cli;
mod serve_cli;
mod service_cli;
mod theme;
mod workspace_index;
mod xray_cli;
mod xray_tap;
mod cache_v2_cli;
mod checkpoint_http;
mod chat_checkpoints;
#[path = "vmm_cli.rs"]
mod vmm_cli;
use workspace_index::CodrafterFlags;

const VERSION: &str = env!("CARGO_PKG_VERSION");

fn top_level_help() -> String {
    format!(
        "bare {VERSION} — Blackwell Accelerated Runtime Engine (GB10)\n\n\
USAGE:\n    bare <COMMAND> [OPTIONS]\n\n\
COMMANDS:\n    diag     Run GB10 CUDA Driver, unified memory, and Anti-Zombie budget diagnostics\n    inspect  Zero-copy mmap and validate model + drafter + tokenizer\n    run      Run single-prompt CLI inference\n    bench    Benchmark a running server or use bare bench <model> locally\n    serve    Start OpenAI- and Anthropic-compatible HTTP/SSE server\n    service  Run bare serve in the background: start, stop, restart, status, logs\n    monitor  Watch live throughput, unified memory, and recent requests\n    xray     Watch where each token comes from: target, drafter or lookup\n    chat     Chat with a running server or use bare chat <model> locally\n    cache    Inspect, prune or clear NVMe SSD prefix cache files\n    theme    Show or set the terminal theme (dark or light), saved between runs\n\nKEY SERVE OPTIONS:\n    --drafter <dflash2|dspark|solospec[:dir]|mtp|none|path>   Speculative drafter\n    --mode <exact|fast>               EXACT (default): bit-identical output; FAST: reordered sums and native W8A8/W4A4\n    --fp8-dense                       FP8 dense projections / LM head\n    --fp8-trunk / --fp8-gdp / --fp8-lm-head / --no-fp8-lm-head  NemoChonk FP8 trunk / GDP / LM head (--fp8-gdp is experimental)\n    --draft-temp-scale <0.05..=2.0>   Scales speculative draft proposal temperature on unseeded sampled decoding (default 0.85 when unset, 1.0 for seeded/exact runs; env BARE_DRAFT_TEMP_SCALE)\n    --shortlist-len <N>               DFlash2 lossless draft shortlist rows (default: 65536 Qwen4, 131072 Inkling, full 202048 head Muse Glimmer)\n    --no-shortlist                    Disable the automatic DFlash2 draft shortlist\n    --batch-lanes <1..=16>             Concurrent requests (default: 2 Muse Glimmer, 1 others; maximum 16 Qwen4, 8 Inkling and Muse Glimmer, 4 NemoChonk)\n    --ssd-cache-dir <path>            Zero-copy O_DIRECT NVMe prefix cache tier\n    --ssd-cache-gb <float>            SSD cache disk cap (default 32.0 GiB)\n\n\
VMM KV OPTIONS (serve, run, bench, chat, diag, inspect):\n{}\n\n\
DIAG OPTIONS:\n    --max-mem-gb <N>      Simulate or cap total unified memory in GiB (e.g. 64)\n    --os-reserve-gb <N>   Override OS safety buffer in GiB (default: 8 for <=72G, 12 otherwise)\n    -h, --help            Print help\n    -V, --version         Print version\n\n\
THEME:\n    --theme <dark|light>  Theme for chat, monitor, xray, bench and serve (this run only)\n    BARE_THEME            Same, from the environment\n    bare theme <name>     Save a theme for future runs (default: dark)",
        vmm_cli::vmm_help_lines().join("\n")
    )
}

const SERVE_HELP: &str = "\
USAGE
    bare serve <model_dir_or_hf_repo> [options]

Model and speed
    --spec  --drafter <dflash2|dspark|solospec[:dir]|path>
    --draft-steps <auto|1..=7> (Muse Glimmer: 1..=15; NemoChonk: see below)
    Qwen3.8 SoloSpec: use temperature 0 for greedy drafts. Press m to see counts.
    Muse Glimmer: --drafter <assistant_dir> uses DFlash-2 for greedy requests.
    Muse Glimmer: --adapter <local-file> loads one projection edit at startup.
    Muse Glimmer: --workspace-index <path[,path]> (repeat for more; default:
    BARE_WORKSPACE_INDEX)  --codrafter  --codrafter-calib  --no-codrafter
    CPU co-drafter: drafts from your files and earlier turns. Off unless one of
    these selects it. --no-codrafter ignores BARE_WORKSPACE_INDEX and cannot be
    combined with the other flags. Needs --mode fast and DFlash-2.
    Muse Glimmer: --verify-width <16|32|48|64> (default: BARE_MUSE_VERIFY_WIDTH,
    else 64, or 32 with --nvfp4-kv). Affects speed only, in --mode fast.
    -mtp <1..=3>  (qwen3_5; --mtp defaults to 1)
    --fp8-dense  --shortlist-len <N>  --no-shortlist  --exact-prefill
    --draft-temp-scale <0.05..=2.0>  Scales speculative draft proposal temperature
    on unseeded sampled decoding (default: 0.85 when unset, 1.0 for seeded/exact
    runs; env BARE_DRAFT_TEMP_SCALE).
    Draft shortlist default: 65536 Qwen4, 131072 Inkling. Muse Glimmer drafts from
    the full 202048-row head; --shortlist-len <N> opts in to a shortlist.
    --shortlist-len 0 uses the full head on Inkling and NemoChonk. Qwen4 needs N >= 7.
    --max-seq-len <N|512K|1M>  --batch-lanes <1..=16>  --prefix-slots <auto|N>
    Batch lanes default: 2 Muse Glimmer, 1 others. Maximum: 16 Qwen4, 8 Inkling and
    Muse Glimmer, 4 NemoChonk. --batch-lanes 1 serves one Muse Glimmer request at a time.

Execution
    --mode <exact|fast> (default: exact). EXACT output is bit-identical to the
    reference. FAST allows reordered sums and native W8A8/W4A4 activation quant.
    Every response carries the mode in an X-Bare-Execution header.

LoRA adapters
    --lora <[name=]path> (repeat for more)  --default-lora <name>
    --lora-scale <f32>  --lora-merge

Prefix cache
    --ssd-cache-dir <path>  --ssd-cache-gb <float> (default 32.0)
    --prefix-cache-ram-percent <0..=95> (default 95% of the RAM left after loading,
    minus the OS reserve)

KV memory (CUDA VMM, on by default where supported)
    --vmm-kv      Use demand-paged VMM KV, overriding BARE_DISABLE_VMM
    --no-vmm-kv   Allocate KV eagerly with cuMemAlloc instead (or BARE_DISABLE_VMM=1)
    --vmm-shrink  Release unused 2 MiB VMM KV granules back to the OS on reset

Sampling defaults (only for requests that omit the field; explicit values always win)
    --default-temperature <0..=2> (default: BARE_DEFAULT_TEMPERATURE)
    --default-top-p <0..=1> (default: BARE_DEFAULT_TOP_P)
    --default-top-k <N|-1> (default: BARE_DEFAULT_TOP_K; 0 or -1 disables)
    --default-min-p <0..=1> (default: BARE_DEFAULT_MIN_P)
    --default-presence-penalty <-2..=2> (default: BARE_DEFAULT_PRESENCE_PENALTY)
    --default-repetition-penalty <(0,4]> (default: BARE_DEFAULT_REPETITION_PENALTY)
    Unset keeps the built-in defaults. /v1/messages caps the temperature at 1.0.

Network and limits
    --host <addr> (default: BARE_HOST, else 127.0.0.1)  --port <N> (default: 8080)
    --api-key <key> (default: BARE_API_KEY)
    --cors-origin <origin> (default: BARE_CORS_ORIGIN; unset sends no CORS headers)
    --max-queue 32  --max-connections 256  --max-connections-per-ip 32
    --first-byte-timeout-ms 5000  --body-grace-ms 10000  --body-min-bytes-per-sec 262144

Display
    --verbose  --no-color  --theme <dark|light>

--verbose shows load diagnostics. --no-color or NO_COLOR prints plain timestamped steps.
When listening, press m to toggle the monitor, q or Esc to return, or Ctrl+C to stop.
The SSD flags override BARE_SSD_CACHE_DIR and BARE_SSD_CACHE_GB.
To keep it running after you close the terminal, use bare service.";

const DIAG_HELP: &str = "\
USAGE
    bare diag [--max-mem-gb <N>] [--os-reserve-gb <N>] [--vmm-kv | --no-vmm-kv]
              [--vmm-shrink]

Checks the GB10 CUDA driver, unified memory, CUDA VMM KV support and the
Anti-Zombie memory budget that models load into.

    --max-mem-gb <N>     Simulate or cap total unified memory in GiB (e.g. 64)
    --os-reserve-gb <N>  OS safety buffer in GiB (default: 8 for <=72G, 12 otherwise)
    --vmm-kv             Report VMM KV support even if BARE_DISABLE_VMM is set
    --no-vmm-kv          Report VMM KV as disabled, like BARE_DISABLE_VMM=1
    --vmm-shrink         Accepted for parity with bare serve; no effect here";

const CACHE_HELP: &str = "\
USAGE
    bare cache status [--dir <path>]   Validate and list the NVMe prefix-cache files
    bare cache clear  [--dir <path>]   Delete every prefix-cache file
    bare cache prune  [--dir <path>] [--keep-fingerprint <32-hex>]
                                       Delete corrupt files and, with --keep-fingerprint,
                                       every file from another model
    bare cache checkpoints [--dir <path>]
                                       List .bssd v2 checkpoints (read-only)
    bare cache verify <id:N|tag> [--dir <path>]
                                       Verify a v2 checkpoint and its segments
    bare cache unpin <id:N|tag> [--dir <path>]
                                       Remove a v2 checkpoint pin
    bare cache gc [--dir <path>]       Delete unreachable v2 segment files
    bare cache prune-legacy [--dir <path>]
                                       Delete top-level legacy .bssd files

--dir defaults to BARE_SSD_CACHE_DIR. Legacy commands only touch .bssd files.";

fn print_help() {
    println!("{}", top_level_help());
}

#[cfg(test)]
mod context_flags {
    #[test]
    fn qwen4_long_context_opt_in() {
        for (value, expected) in [("262144", 262_144), ("512K", 524_288), ("1M", 1_048_576)] {
            let mut i = 0;
            let args = ["--max-seq-len".to_owned(), value.to_owned()];
            assert_eq!(super::parse_context_tokens(&args, &mut i).unwrap(), expected);
            assert_eq!(i, 1);
        }
    }
}

const DEFAULT_DUMP_SHARD_TOKENS: usize = 32768;
const DEFAULT_DUMP_TOP_K: usize = 16;

/// `--dump-dflash-features` and its companion flags (`bare run` only).
#[derive(Clone, Debug, Default)]
struct DumpFlags {
    dir: Option<PathBuf>,
    shard_tokens: Option<usize>,
    top_k: Option<usize>,
    corpus: Option<PathBuf>,
}

impl DumpFlags {
    fn parse_flag(&mut self, args: &[String], i: &mut usize) -> Result<bool, String> {
        match args[*i].as_str() {
            "--dump-dflash-features" => {
                self.dir = Some(PathBuf::from(parse_str_flag(
                    args,
                    i,
                    "--dump-dflash-features",
                )?))
            }
            "--dump-shard-tokens" => {
                let value = parse_u64_flag(args, i, "--dump-shard-tokens")?;
                self.shard_tokens = Some(
                    usize::try_from(value)
                        .map_err(|_| "--dump-shard-tokens is too large".to_owned())?,
                );
            }
            "--dump-top-k" => {
                let value = parse_u64_flag(args, i, "--dump-top-k")?;
                self.top_k = Some(
                    usize::try_from(value)
                        .map_err(|_| "--dump-top-k is too large".to_owned())?,
                );
            }
            "--dump-corpus" => {
                self.corpus = Some(PathBuf::from(parse_str_flag(args, i, "--dump-corpus")?))
            }
            _ => return Ok(false),
        }
        Ok(true)
    }

    fn requested(&self) -> bool {
        self.dir.is_some()
            || self.shard_tokens.is_some()
            || self.top_k.is_some()
            || self.corpus.is_some()
    }

    fn validate_common(&self) -> Result<(), String> {
        if !self.requested() {
            return Ok(());
        }
        if self.dir.is_none() {
            for (present, flag) in [
                (self.shard_tokens.is_some(), "--dump-shard-tokens"),
                (self.top_k.is_some(), "--dump-top-k"),
                (self.corpus.is_some(), "--dump-corpus"),
            ] {
                if present {
                    return Err(format!("{flag} requires --dump-dflash-features"));
                }
            }
            return Err("--dump-dflash-features requires an output directory".into());
        }
        if self.shard_tokens == Some(0) {
            return Err("--dump-shard-tokens must be at least 1".into());
        }
        if let Some(top_k) = self.top_k {
            if top_k > 202048 {
                return Err(format!(
                    "--dump-top-k must be between 0 and 202048, got {top_k}"
                ));
            }
        }
        Ok(())
    }

    fn validate_source(&self, prompt_explicit: bool, prompt_file: Option<&Path>) -> Result<(), String> {
        if !self.requested() {
            return Ok(());
        }
        if self.corpus.is_some() && (prompt_explicit || prompt_file.is_some()) {
            return Err("--dump-corpus cannot be combined with --prompt or --prompt-file".into());
        }
        if self.corpus.is_none() && !prompt_explicit && prompt_file.is_none() {
            return Err("--dump-dflash-features requires --prompt, --prompt-file or --dump-corpus".into());
        }
        Ok(())
    }

    fn validate(&self, prompt_explicit: bool, prompt_file: Option<&Path>) -> Result<(), String> {
        self.validate_common()?;
        self.validate_source(prompt_explicit, prompt_file)
    }

    fn config(&self) -> Option<muse_glimmer_cli::DumpConfig> {
        Some(muse_glimmer_cli::DumpConfig {
            dir: self.dir.clone()?,
            shard_tokens: self.shard_tokens.unwrap_or(DEFAULT_DUMP_SHARD_TOKENS),
            top_k: self.top_k.unwrap_or(DEFAULT_DUMP_TOP_K),
            corpus: self.corpus.clone(),
        })
    }
}

fn parse_context_tokens(args: &[String], idx: &mut usize) -> Result<usize, String> {
    match args.get(*idx + 1).map(String::as_str) {
        Some("512K" | "512k") => { *idx += 1; Ok(524_288) }
        Some("1M" | "1m") => { *idx += 1; Ok(1_048_576) }
        _ => Ok(parse_u64_flag(args, idx, "--max-seq-len")? as usize),
    }
}

fn parse_u64_flag(args: &[String], idx: &mut usize, flag: &str) -> Result<u64, String> {
    let next = args
        .get(*idx + 1)
        .ok_or_else(|| format!("missing value for {flag}"))?;
    *idx += 1;
    next.parse::<u64>()
        .map_err(|_| format!("invalid integer for {flag}: {next}"))
}

/// Parses `--draft-steps <auto|1..=15>`; `auto` maps to `DRAFT_STEPS_AUTO`. Only Muse
/// Glimmer and NemoChonk verify more than seven proposals, see [`check_model_flags`].
fn parse_draft_steps_flag(args: &[String], idx: &mut usize) -> Result<usize, String> {
    let next = args
        .get(*idx + 1)
        .ok_or_else(|| String::from("missing value for --draft-steps"))?;
    *idx += 1;
    if next.eq_ignore_ascii_case("auto") {
        return Ok(DRAFT_STEPS_AUTO);
    }
    match next.parse::<usize>() {
        Ok(k) if (1..=15).contains(&k) => Ok(k),
        _ => Err(format!("--draft-steps must be auto or 1..=7 (1..=15 for Muse Glimmer and NemoChonk DFlash-2), got {next}")),
    }
}

/// Qwen4 shortlists must cover the seven protocol tokens. Inkling and NemoChonk
/// treat `--shortlist-len 0` as the full draft head.
fn check_qwen4_shortlist(kind: ModelKind, len: Option<usize>, disabled: bool) -> Result<(), String> {
    if disabled || kind != ModelKind::Qwen4Moe {
        return Ok(());
    }
    if let Some(n) = len {
        if n < 7 {
            return Err(format!("--shortlist-len for Qwen4 must be at least 7, got {n}"));
        }
    }
    Ok(())
}

fn check_model_flags(kind: ModelKind, steps: usize, adapter: Option<&Path>) -> Result<(), String> {
    if kind != ModelKind::MuseGlimmer && adapter.is_some() {
        return Err("--adapter requires Muse Glimmer".into());
    }
    // NemoChonk checks the drafter as well, see `NemoChonkModes::resolve`.
    let wide = matches!(kind, ModelKind::MuseGlimmer | ModelKind::NemoChonk);
    if !wide && steps != DRAFT_STEPS_AUTO && steps > 7 {
        return Err(format!("--draft-steps must be auto or 1..=7, got {steps}"));
    }
    Ok(())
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

#[derive(Clone, Debug, PartialEq, Eq)]
enum DrafterChoice {
    Auto,
    Dspark,
    Dflash2(Option<PathBuf>),
    SoloSpec(Option<PathBuf>),
}

fn parse_drafter_flag(
    args: &[String],
    idx: &mut usize,
    current: &mut DrafterChoice,
) -> Result<(), String> {
    let v = parse_str_flag(args, idx, "--drafter")?;
    let choice = match v.as_str() {
        "dspark" => DrafterChoice::Dspark,
        "dflash2" => DrafterChoice::Dflash2(None),
        "solospec" => DrafterChoice::SoloSpec(None),
        "solospec:" => return Err("expected a SoloSpec checkpoint path after 'solospec:'".into()),
        other if other.starts_with("solospec:") => {
            DrafterChoice::SoloSpec(Some(other["solospec:".len()..].into()))
        }
        other => DrafterChoice::Dflash2(Some(PathBuf::from(other))),
    };
    if *current != DrafterChoice::Auto && *current != choice {
        return Err("conflicting --drafter selections; choose one drafter".into());
    }
    *current = choice;
    Ok(())
}

const DEFAULT_INKLING_SHORTLIST_LEN: usize = 131_072;

/// Shortlist flags shared by `run`, `bench`, `chat` and `serve`.
/// When `--shortlist-len` is omitted, Qwen4 defaults to 65,536 and Inkling defaults
/// to 131,072 (stripping ~69K rare-ideograph/unused rows with 0% acceptance loss).
/// Muse Glimmer defaults to its full 202,048-row head.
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

fn resolve_decode_model(
    spec: &Path,
    choice: &DrafterChoice,
    use_spec: bool,
    mtp: usize,
) -> Result<(PathBuf, ModelKind), String> {
    // Reject incompatible modes before cache resolution can download an MTP shard.
    if use_spec && mtp != 0 {
        return Err("--drafter and --mtp cannot be combined".into());
    }
    let dir = resolve_model_dir(&spec.to_string_lossy(), use_spec, mtp != 0)?;
    let kind = ModelKind::detect(&dir)?;
    if kind == ModelKind::MuseGlimmer && use_spec && !matches!(choice, DrafterChoice::Dflash2(_)) {
        return Err("Muse Glimmer requires --drafter dflash2 or <assistant_dir>".into());
    }
    if kind != ModelKind::Qwen35 {
        if matches!(choice, DrafterChoice::SoloSpec(_)) {
            return Err("SoloSpec requires qwen3_5".into());
        }
        if mtp != 0 {
            return Err("--mtp requires qwen3_5".into());
        }
    }
    Ok((dir, kind))
}

fn qwen_accelerator(
    choice: &DrafterChoice,
    enabled: bool,
    mtp: usize,
) -> Result<qwen35_cli::Accelerator, String> {
    use qwen35_cli::Accelerator;
    if !enabled {
        return Ok(if mtp == 0 {
            Accelerator::Target
        } else {
            Accelerator::Mtp(mtp)
        });
    }
    if let DrafterChoice::SoloSpec(explicit) = choice {
        let path = explicit.clone().unwrap_or_else(|| {
            hf_hub_dir().join(
                "models--nvidia--Qwen3.8-27B-SoloSpec/snapshots/2e1c77c5e46b2553cb15bafde6ea8a33852eb879",
            )
        });
        for file in [
            "adapter_model.safetensors",
            "adapter_config.json",
            "litetree/head.safetensors",
            "litetree/config.json",
        ] {
            if !path.join(file).is_file() {
                return Err(format!("SoloSpec checkpoint {} missing {file}", path.display()));
            }
        }
        return Ok(Accelerator::SoloSpec(path));
    }
    let DrafterChoice::Dflash2(explicit) = choice else {
        return Err(
            "qwen3_5 speculation requires --drafter dflash2, solospec or a Qwen DFlash2 checkpoint path"
                .into(),
        );
    };
    let path = explicit.clone().unwrap_or_else(|| {
        hf_hub_dir().join(
            "models--z-lab--Qwen3.8-27B-DFlash2/snapshots/50307d4c4cde6860d4eee73e2547cd786fe8e8a4",
        )
    });
    resolve_dflash2_dir(Some(&path)).map(Accelerator::Dflash2)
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
        DrafterChoice::SoloSpec(_) => Err("SoloSpec requires qwen3_5".into()),
        DrafterChoice::Auto | DrafterChoice::Dspark => {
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
                bare_model::startup::step(bare_model::startup::Step::Shortlist);
                let sl = DraftShortlist::for_inkling(target_dir, shortlist_len)?;
                drafter.attach_shortlist(engine, &sl)?;
                let message = || format!("DFlash2 shortlist active: {} / {} tokens", sl.token_ids().len(), vocab);
                bare_model::startup::diagnostic(message, |_| message());
                bare_model::startup::report(bare_model::startup::Event::Shortlist(sl.token_ids().len()));
            }
            Ok(drafter)
        }
    }
}

/// `--drafter mtp` and `--drafter none` name no directory.
pub(crate) fn is_builtin_drafter(path: &Path) -> bool {
    let name = path.to_string_lossy();
    name.eq_ignore_ascii_case("mtp") || name.eq_ignore_ascii_case("none")
}

/// Whether to load the built-in MTP drafter. A DFlash-2 drafter replaces it.
pub(crate) fn nemochonk_mtp(choice: &DrafterChoice, _use_spec: bool) -> Result<bool, String> {
    match choice {
        DrafterChoice::Dflash2(path) => Ok(path
            .as_ref()
            .is_some_and(|path| path.to_string_lossy().eq_ignore_ascii_case("mtp"))),
        // Load built-in MTP by default; `--drafter none` / `--no-mtp` turn it off.
        DrafterChoice::Auto => Ok(true),
        _ => Err("NemoChonk --drafter must be none, mtp, dflash2 or a DFlash-2 directory".into()),
    }
}

fn nemochonk_modes(
    exec_mode: ExecMode,
    flags: &nemochonk_cli::NemoChonkFlags,
    choice: &DrafterChoice,
    no_mtp: bool,
    fp8_trunk: bool,
    codrafter: bool,
    draft_steps: usize,
) -> Result<nemochonk_cli::NemoChonkModes, String> {
    let steps = (draft_steps != DRAFT_STEPS_AUTO).then_some(draft_steps);
    let mut modes = nemochonk_cli::NemoChonkModes::resolve(
        flags, choice, no_mtp, fp8_trunk, codrafter, steps, |name| env::var(name).ok(),
    )?;
    modes.exec_mode = exec_mode;
    // `resolve` does not take exec_mode; re-resolve so FAST + fp8-trunk can auto-enable.
    modes.fp8_lm_head = nemochonk_cli::resolve_fp8_lm_head(
        flags.fp8_lm_head,
        exec_mode,
        fp8_trunk,
        env::var("BARE_NEMOCHONK_FP8_LM_HEAD")
            .ok()
            .as_deref()
            .filter(|value| !value.trim().is_empty()),
    );
    Ok(modes)
}

/// Reject `--codrafter` for models without a co-drafter.
fn check_codrafter(on: bool, kind: ModelKind) -> Result<(), String> {
    if kind == ModelKind::NemoChonk {
        return Ok(());
    }
    muse_glimmer_cli::check_codrafter(on, kind)
}

#[allow(clippy::too_many_arguments)]
fn nemochonk_opts(
    max_seq_len: Option<usize>,
    mem_cfg: &MemoryGuardConfig,
    modes: nemochonk_cli::NemoChonkModes,
    prefix_slots: Option<usize>,
    ssd_cache: Option<SsdCacheConfig>,
    reasoning_effort: bare_model::NemoChonkReasoningEffort,
    system: Option<String>,
    json_schema: Option<String>,
    warmup: usize,
    iters: usize,
    shortlist_len: Option<usize>,
    no_shortlist: bool,
) -> nemochonk_cli::NemoChonkCliOptions {
    let mut opts = nemochonk_cli::NemoChonkCliOptions::from_vmm_env();
    opts.max_seq_len = max_seq_len;
    opts.max_mem_gb = mem_cfg
        .max_mem_bytes
        .map(|bytes| bytes as f64 / GIB as f64);
    opts.set_modes(modes);
    opts.prefix_slots = prefix_slots;
    opts.ssd_cache = ssd_cache;
    opts.reasoning_effort = reasoning_effort;
    opts.system = system;
    opts.json_schema = json_schema;
    opts.warmup = warmup;
    opts.iters = iters;
    opts.shortlist_len = shortlist_len;
    opts.no_shortlist = no_shortlist;
    opts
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

fn parse_mode_flag(args: &[String], i: &mut usize) -> Result<ExecMode, String> {
    ExecMode::parse(&parse_str_flag(args, i, "--mode")?)
}

/// `execution` object of a `BARE_BENCH_JSON` line.
pub(crate) fn execution_json(mode: ExecMode, fp8_dense: bool, qwen4: bool) -> serde_json::Value {
    serde_json::json!({
        "mode": mode.as_str(),
        "dense": if fp8_dense { "fp8" } else { "bf16" },
        "reordered_ops": if qwen4 { mode.reordered_ops() } else { &[] },
    })
}

fn parse_adapter(
    path: &mut Option<PathBuf>,
    args: &[String],
    i: &mut usize,
) -> Result<bool, String> {
    if args[*i] != "--adapter" {
        return Ok(false);
    }
    if path.is_some() {
        return Err("--adapter may be specified only once".into());
    }
    let value = parse_str_flag(args, i, "--adapter")?;
    if value.trim().is_empty() || value.starts_with('-') {
        return Err("--adapter requires a local file path".into());
    }
    *path = Some(value.into());
    Ok(true)
}

/// Collect the `run` and `bench` flags into the settings shared with
/// `chat` and `serve`. `--mode` is parsed through
/// `ExecMode::parse`, so an invalid value fails before model resolution.
#[allow(clippy::too_many_arguments)]
fn muse_options(
    exec_mode: ExecMode,
    context: Option<usize>,
    mem_cfg: MemoryGuardConfig,
    prefix_slots: Option<usize>,
    ssd: Option<SsdCacheConfig>,
    shortlist: &ShortlistFlags,
    nvfp4_kv: bool,
    show_thinking: bool,
    prefill_chunk: Option<usize>,
    adapter: Option<PathBuf>,
    codrafter: CodrafterFlags,
    use_codrafter: bool,
    verify_width: Option<usize>,
) -> muse_glimmer_cli::MuseOptions {
    muse_glimmer_cli::MuseOptions {
        adapter,
        codrafter,
        use_codrafter,
        verify_width,
        context,
        mem_cfg,
        exec_mode,
        prefix_slots,
        ssd_cache: ssd,
        shortlist_len: shortlist.len,
        no_shortlist: shortlist.disabled,
        nvfp4_kv,
        show_thinking,
        prefill_chunk: prefill_chunk
            .map(muse_glimmer_cli::clamp_prefill_chunk)
            .unwrap_or_else(|| muse_glimmer_cli::prefill_chunk_size(exec_mode)),
        prefill_chunk_explicit: prefill_chunk.or_else(muse_glimmer_cli::env_prefill_chunk).is_some(),
    }
}

/// Lanes that `bare serve` gives Muse Glimmer when `--batch-lanes` is omitted.
const DEFAULT_MUSE_BATCH_LANES: usize = 2;

/// Lanes of `bare serve`: the requested number, else the default of the model.
///
/// LoRA adapters do not limit it. Concurrent requests may carry different adapters
/// and are admitted into separate paged lanes.
fn resolve_serve_batch_lanes(kind: ModelKind, requested: Option<usize>) -> usize {
    requested.unwrap_or(match kind {
        ModelKind::MuseGlimmer => DEFAULT_MUSE_BATCH_LANES,
        _ => 1,
    })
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

/// Preserve the existing standalone --mtp form (including before MODEL).
fn parse_mtp_flag(args: &[String], idx: &mut usize) -> Result<usize, String> {
    let numeric = args.get(*idx + 1).is_some_and(|s| {
        s.trim_start_matches(['-', '+']).starts_with(|c: char| c.is_ascii_digit())
    });
    if args[*idx] == "--mtp" && !numeric {
        return Ok(1);
    }
    let value = parse_str_flag(args, idx, "-mtp")?;
    bare_model::qwen35::parse_mtp_depth(&value)
}

fn parse_f32_flag(args: &[String], idx: &mut usize, flag: &str) -> Result<f32, String> {
    let next = args
        .get(*idx + 1)
        .ok_or_else(|| format!("missing value for {flag}"))?;
    *idx += 1;
    next.parse::<f32>()
        .map_err(|_| format!("invalid float for {flag}: {next}"))
}

/// Parses `--draft-temp-scale <0.05..=2.0>`. Pure: does not read or write the process environment.
fn parse_draft_temp_scale_flag(args: &[String], idx: &mut usize) -> Result<f32, String> {
    let next = args
        .get(*idx + 1)
        .ok_or_else(|| String::from("missing value for --draft-temp-scale"))?;
    *idx += 1;
    let value = next.parse::<f32>().map_err(|_| {
        format!("--draft-temp-scale must be a finite float in 0.05..=2.0, got {next}")
    })?;
    if !value.is_finite() || !(0.05..=2.0).contains(&value) {
        return Err(format!(
            "--draft-temp-scale must be a finite float in 0.05..=2.0, got {next}"
        ));
    }
    Ok(value)
}

/// Applies an explicit `--draft-temp-scale` for this process. Call only at runtime dispatch.
fn apply_draft_temp_scale(scale: Option<f32>) {
    if let Some(value) = scale {
        env::set_var("BARE_DRAFT_TEMP_SCALE", value.to_string());
    }
}

/// Reads `--draft-temp-scale` from argv without mutating the environment.
fn draft_temp_scale_from_args(args: &[String]) -> Result<Option<f32>, String> {
    let mut scale = None;
    let mut i = 0;
    while i < args.len() {
        if args[i] == "--draft-temp-scale" {
            scale = Some(parse_draft_temp_scale_flag(args, &mut i)?);
        }
        i += 1;
    }
    Ok(scale)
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
    let mut vmm = vmm_cli::VmmFlags::default();
    let mut i = 0;
    while i < args.len() {
        if vmm.parse_flag(&args[i]) {
            i += 1;
            continue;
        }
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
                println!("{DIAG_HELP}");
                return Ok(());
            }
            other => return Err(format!("unexpected argument for `bare diag`: {other}")),
        }
        i += 1;
    }

    vmm.apply()?;
    let report = run_system_diag(cfg)?;
    print!("{report}");
    Ok(())
}

fn run_inspect(args: &[String]) -> Result<(), String> {
    let mut adapter = None;
    let mut target_flags = qwen35_cli::TargetOnlyFlags::default();
    let mut mtp = 0;
    let mut model_dir: Option<PathBuf> = None;
    let mut context = None;
    let mut mem_cfg = MemoryGuardConfig::default();
    let mut drafter = DrafterChoice::Auto;
    let mut draft_steps = DRAFT_STEPS_AUTO;
    let mut exec_mode = ExecMode::default();
    let mut fp8_dense = false;
    let mut lora_flags = qwen4_cli::LoraFlags::default();
    let mut vmm = vmm_cli::VmmFlags::default();
    let mut i = 0;
    while i < args.len() {
        target_flags.observe(&args[i]);
        if parse_adapter(&mut adapter, args, &mut i)?
            || lora_flags.parse_flag(args, &mut i)?
            || vmm.parse_flag(&args[i])
        {
            i += 1;
            continue;
        }
        match args[i].as_str() {
            "--mtp" | "-mtp" => mtp = parse_mtp_flag(args, &mut i)?,
            "--max-seq-len" => context = Some(parse_u64_flag(args, &mut i, "--max-seq-len")? as usize),
            "--max-mem-gb" => {
                let gb = parse_u64_flag(args, &mut i, "--max-mem-gb")?;
                mem_cfg.max_mem_bytes = Some(gb.saturating_mul(GIB));
            }
            "--drafter" => parse_drafter_flag(args, &mut i, &mut drafter)?,
            "--draft-steps" => draft_steps = parse_draft_steps_flag(args, &mut i)?,
            "--mode" => exec_mode = parse_mode_flag(args, &mut i)?,
            "--fp8-dense" => fp8_dense = true,
            "-h" | "--help" => {
                println!(
                    "USAGE: bare inspect <model_dir> [--max-seq-len <N> (qwen3_5)] [-mtp <1..=3> (qwen3_5); --mtp defaults to 1] [--drafter <dflash2|dflash2_dir> (Muse Glimmer auto-discovers its assistant)] [--draft-steps <auto|1..=7> (Muse Glimmer: 1..=15)] [--mode <exact|fast>] [--fp8-dense] [--max-mem-gb <N>] [--adapter <local-file> (Muse Glimmer projection)] [--lora <[name=]path>] [--default-lora <name>] [--lora-scale <f32>] [--lora-merge] [--vmm-kv | --no-vmm-kv] [--vmm-shrink]"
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

    let vmm_mode = vmm.apply()?;
    let inspect = || -> Result<(), String> {
        let model_spec = model_dir.ok_or_else(|| String::from("usage: bare inspect <model_dir_or_hf_repo>"))?;
        let dir = resolve_model_dir(&model_spec.to_string_lossy(), true, mtp != 0)?;
        let kind = ModelKind::detect(&dir)?;
        check_model_flags(kind, draft_steps, adapter.as_deref())?;
        if kind == ModelKind::Qwen35 {
            return qwen35_cli::inspect(&dir, context, mem_cfg, mtp);
        }
        if mtp != 0 {
            return Err("--mtp requires qwen3_5".into());
        }
        if kind == ModelKind::MuseGlimmer {
            muse_glimmer_cli::check_flags(args, !matches!(drafter, DrafterChoice::Auto))?;
            return muse_glimmer_cli::inspect(
                &dir,
                context,
                mem_cfg,
                &drafter,
                draft_steps,
                exec_mode,
                adapter.as_deref(),
            );
        }
        let drafter_path = match &drafter {
            DrafterChoice::Dflash2(Some(path)) => Some(path.as_path()),
            _ => None,
        };
        if context.is_some() {
            return Err("inspect --max-seq-len requires qwen3_5".into());
        }
        if kind == ModelKind::NemoChonk {
            return run_inspect_nemochonk(&dir, vmm_mode);
        }
        if !lora_flags.specs.is_empty() {
            print_lora_inspect(&lora_flags)?;
        }
        if Qwen4Config::is_qwen4_dir(&dir) {
            return run_inspect_qwen4(&dir, &mem_cfg, drafter_path, fp8_dense);
        }
        if drafter_path.is_some() || fp8_dense {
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
    };
    inspect()?;
    print_vmm_inspect_section(vmm_mode);
    Ok(())
}

fn run_inspect_nemochonk(
    dir: &Path,
    vmm_mode: vmm_cli::VmmEffectiveMode,
) -> Result<(), String> {
    let inspect = bare_model::NemoChonkInspect::from_dir(dir)?;
    let cfg = &inspect.config;
    let weights = &inspect.weights;
    let vmm_label = match vmm_mode {
        vmm_cli::VmmEffectiveMode::Enabled => "enabled",
        vmm_cli::VmmEffectiveMode::DisabledByFlag => "disabled (--no-vmm-kv)",
        vmm_cli::VmmEffectiveMode::DisabledByEnv => "disabled (BARE_DISABLE_VMM)",
    };
    println!("=== BARE Model Inspect ===");
    println!("Model dir     : {}", dir.display());
    println!(
        "Architecture  : NemoChonk (Mistral 5 Nano) | dim={} vocab={} max_pos={}",
        cfg.dim, cfg.vocab_size, cfg.max_position_embeddings
    );
    println!(
        "Layers        : {} sublayers -> {} blocks ({} Gated DeltaProduct mixers, {} DSA mixers, {} dense FFNs, {} Shortcut-MoE, {} mixer-only)",
        inspect.n_sublayers,
        inspect.n_blocks,
        inspect.n_gdp,
        inspect.n_dsa,
        inspect.n_dense_ffn,
        inspect.n_moe,
        inspect.n_mixer_only,
    );
    println!(
        "Active params : {:.2}B per token ({} experts, top-{} routed, shared experts on)",
        inspect.active_params_per_token as f64 / 1e9,
        cfg.moe.num_experts,
        cfg.moe.num_experts_per_tok,
    );
    println!(
        "Weights       : {:.2} GiB total (text trunk + MXFP4 experts + embed/head + MTP)",
        inspect.estimate_weights_bytes() as f64 / GIB as f64
    );
    println!(
        "  MXFP4 experts : {:.2} GiB",
        weights.mxfp4_routed_experts as f64 / GIB as f64
    );
    println!(
        "  BF16 trunk    : {:.2} GiB",
        weights.text_trunk as f64 / GIB as f64
    );
    println!(
        "  Embed + head  : {:.2} GiB",
        weights.embed_and_head as f64 / GIB as f64
    );
    println!("  MTP           : {:.2} GiB", weights.mtp as f64 / GIB as f64);
    println!(
        "  Vision skipped: {:.2} GiB (text-only inspect)",
        weights.vision_skipped as f64 / GIB as f64
    );
    println!(
        "KV bytes/tok  : {} total (target {} FP8 DSA + indexer, MTP {})",
        inspect.estimate_kv_bytes_per_token(),
        inspect.kv_bytes_per_token_target,
        inspect.kv_bytes_per_token_mtp,
    );
    println!("Sampling      : recommended temp=1.0, top_p=1.0, min_p=0.005 (see --default-min-p)");
    println!("VMM KV        : mode={vmm_label} (device status in VMM section below)");
    Ok(())
}

fn print_vmm_inspect_section(vmm_mode: vmm_cli::VmmEffectiveMode) {
    let (device_supported, granularity_bytes) = CudaDevice::get(0)
        .and_then(|device| bare_cuda::vmm::VmmCapabilities::probe(&device))
        .map(|caps| (caps.supported, caps.recommended_granularity_bytes))
        .unwrap_or((false, 0));
    let view = vmm_cli::VmmStatusView {
        mode: vmm_mode,
        device_supported,
        fallback_eager: vmm_mode != vmm_cli::VmmEffectiveMode::Enabled || !device_supported,
        granularity_bytes,
        reserved_virtual_bytes: 0,
        committed_physical_bytes: 0,
        peak_committed_bytes: 0,
    };
    println!();
    for line in vmm_cli::format_vmm_inspect_section(&view) {
        println!("{line}");
    }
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
    layout: bare_runtime::mem_guard::Qwen4StateLayout,
    total_bytes: u64,
    weights_bytes: u64,
    drafter_bytes: u64,
) -> String {
    let os_reserve = if total_bytes <= 72 * GIB {
        8 * GIB
    } else {
        12 * GIB
    };
    let b = layout.budget(total_bytes, os_reserve, weights_bytes, drafter_bytes, 1);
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
    let ple_kind = if cfg.ple_dtype() == bare_model::DType::BF16 {
        "BF16"
    } else {
        "FP8"
    };
    let ple_rows = inspect
        .ple_shards
        .bytes
        .checked_div(
            inspect.ple_shards.tensors
                * (cfg.hidden_size / 16 * cfg.ple_dtype().element_size_bytes()) as u64,
        )
        .unwrap_or(0);
    println!(
        "PLE           : layer_ids {:?} (1-indexed) -> {} layer(s) | {} {ple_kind} shards [{ple_rows}, {}]",
        cfg.ple_layer_ids,
        cfg.ple_layers_zero_based().len(),
        cfg.split_ngram_parts,
        cfg.hidden_size / 16
    );
    let projection = if cfg.native_fp8_projections > 0 {
        "FP8"
    } else {
        "BF16"
    };
    println!(
        "MoE           : {} experts, top-{} | intermediate {} | shared_expert {projection} + gate [1, {}]",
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
        "Quantization  : {} | NVFP4 group_size 16 x{} expert layers | {ple_kind} PLE | {} native FP8 projections",
        cfg.quant_algo, cfg.nvfp4_expert_layers, cfg.native_fp8_projections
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

    let weights_bytes = bare_model::Qwen4Weights::planned_gpu_bytes(dir, cfg, fp8_dense)?;
    let layout = cfg.state_layout();
    let drafter_bytes = qwen4_cli::draft_bytes(
        dir,
        cfg,
        &qwen4_cli::Qwen4CliOptions {
            drafter: drafter_dir,
            fp8_dense,
            ..Default::default()
        },
    )?;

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
        layout.fixed,
        layout.fixed as f64 / MIB as f64
    );
    println!(
        "Growing state : {} bytes/token ({:.2} KiB/token)",
        layout.per_token,
        round2(layout.per_token as f64 / 1024.0)
    );
    println!(
        "State tiers   : 262,144 tok -> {:.2} GiB | 524,288 tok -> {:.2} GiB | 1,048,576 tok -> {:.2} GiB",
        round2((layout.per_token * 262_144) as f64 / GIB as f64),
        round2((layout.per_token * 524_288) as f64 / GIB as f64),
        round2((layout.per_token * 1_048_576) as f64 / GIB as f64)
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
            qwen4_budget_row(&label, layout, total, weights_bytes, drafter_bytes)
        );
    }
    println!(
        "Cold-Load Time: {:.1} ms",
        t0.elapsed().as_secs_f64() * 1000.0
    );
    Ok(())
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

/// Printed by `--help` of `run`, `bench`, `serve` and `chat`.
const NEMOCHONK_HELP: &str = "\
NemoChonk
    --drafter <none|mtp|dflash2|path> (default: mtp). A path is a DFlash-2 directory
    with config.json and model.safetensors. dflash2 takes it from --drafter-dir <path>
    or BARE_DFLASH2_DIR. DFlash-2 replaces the MTP drafter. --no-mtp drops MTP.
    --draft-steps <auto|1..=15>: tokens per DFlash-2 draft (default:
    BARE_NEMOCHONK_DFLASH_K, else 7).
    --codrafter drafts repeated text on the CPU, ahead of the other drafter.
    The target verifies every drafted token.
    --fp8-trunk  FP8 trunk projections: attention and dense layers (default: BF16).
    --fp8-gdp    EXPERIMENTAL opt-in: FP8 GDP projections. Combines with --fp8-trunk.
    --fp8-lm-head / --no-fp8-lm-head  FP8 LM head. Default: on in --mode fast with
    --fp8-trunk, else BF16. Env BARE_NEMOCHONK_FP8_LM_HEAD=1 or 0 overrides the default.
    Embeddings, router gates and norms always stay BF16. FP8 changes the
    target's own output; without these flags the trunk stays BF16.
    --mode fast  Tensor-core DSA indexer, W8A8/W4A4 prefill, 8-warp MQA and 4096-row
    solo chunks. Output can differ from --mode exact (default); caches stay separate.";

const RUN_USAGE: &str = "USAGE: bare run <model_dir_or_hf_repo> [--prompt <text>] [--prompt-file <path>] [--image <path_or_url>] [--max-tokens <N>] [--max-seq-len <N>] [--draft-steps <auto|1..=7> (Muse Glimmer, NemoChonk DFlash-2: 1..=15)] [--prefill-chunk <1..=4096>] [--exact-prefill] [--temperature <F>] [--top-p <F>] [--top-k <N>] [--presence-penalty <F>] [--repetition-penalty <F>] [--seed <N>] [--stop <S>] [--reasoning-effort <level>] [--raw] [--system <text>] [--json-schema <spec>] [-mtp <1..=3> (qwen3_5); --mtp defaults to 1] [--spec | --drafter <dflash2|dspark|solospec[:dir]|path|mtp|none>] [--drafter-dir <path> (NemoChonk)] [--fp8-dense] [--fp8-trunk] [--fp8-gdp (experimental)] [--fp8-lm-head | --no-fp8-lm-head] (NemoChonk) [--draft-temp-scale <0.05..=2.0>] [--mode <exact|fast>] [--shortlist-len <N> (default: 65536 Qwen4, 131072 Inkling, full 202048 head Muse Glimmer)] [--no-shortlist] [--prefix-slots <auto|N>] [--ssd-cache-dir <path>] [--ssd-cache-gb <float>] [--save-checkpoint <tag>] [--restore-checkpoint <id:N|tag>] [--nvfp4-kv] [--show-thinking] [--adapter <local-file> (Muse Glimmer projection)] [--workspace-index <path[,path]>] [--codrafter] [--codrafter-calib] [--no-codrafter] [--verify-width <16|32|48|64>] [--dump-dflash-features <dir> [--dump-corpus <jsonl>] [--dump-shard-tokens <N> (default 32768)] [--dump-top-k <K> (default 16; 0 disables logits)]] [--vmm-kv | --no-vmm-kv] [--vmm-shrink]";

fn run_inference(args: &[String]) -> Result<(), String> {
    let mut adapter = None;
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
    let mut fp8_trunk = false;
    let mut nemochonk_flags = nemochonk_cli::NemoChonkFlags::default();
    let mut exec_mode = ExecMode::default();
    let mut draft_temp_scale = None;
    let mut use_spec = false;
    let mut drafter_choice = DrafterChoice::Auto;
    let mut no_mtp = false;
    let mut sampling = SamplingParams::default();
    let mut reasoning_effort = None;
    let mut reasoning_raw: Option<String> = None;
    let mut mem_cfg = MemoryGuardConfig::default();
    let mut shortlist = ShortlistFlags::default();
    let mut lora_flags = qwen4_cli::LoraFlags::default();
    let mut codrafter = CodrafterFlags::default();
    let mut use_codrafter = false;
    let mut verify_width = None;
    let mut vmm = vmm_cli::VmmFlags::default();
    let mut system: Option<String> = None;
    let mut json_schema: Option<String> = None;
    let mut muse_prefix_slots: Option<usize> = None;
    let mut muse_ssd_dir: Option<PathBuf> = None;
    let mut muse_ssd_bytes: Option<u64> = None;
    let mut save_checkpoint: Option<String> = None;
    let mut restore_checkpoint: Option<String> = None;
    let mut nvfp4_kv = false;
    let mut show_thinking = false;
    let mut dump_flags = DumpFlags::default();
    let mut prompt_given = false;
    let mut prompt_file: Option<PathBuf> = None;

    let mut qwen35_flags = qwen35_cli::TargetOnlyFlags::default();
    let mut mtp = 0;
    let mut i = 0;
    while i < args.len() {
        qwen35_flags.observe(&args[i]);
        if parse_adapter(&mut adapter, args, &mut i)?
            || shortlist.parse_flag(args, &mut i)?
            || lora_flags.parse_flag(args, &mut i)?
            || codrafter.parse_flag(args, &mut i)?
            || nemochonk_flags.parse_flag(args, &mut i)?
            || muse_glimmer_cli::parse_codrafter(&mut use_codrafter, &args[i])
            || muse_glimmer_cli::parse_verify_width(&mut verify_width, args, &mut i)?
            || vmm.parse_flag(&args[i])
            || dump_flags.parse_flag(args, &mut i)?
        {
            i += 1;
            continue;
        }
        match args[i].as_str() {
            "--mtp" | "-mtp" => mtp = parse_mtp_flag(args, &mut i)?,
            "--no-mtp" => no_mtp = true,
            "--prompt" => {
                prompt = parse_str_flag(args, &mut i, "--prompt")?;
                prompt_given = true;
            }
            "--prompt-file" => {
                if prompt_file.is_some() {
                    return Err("--prompt-file may be specified only once".into());
                }
                prompt_file = Some(PathBuf::from(parse_str_flag(args, &mut i, "--prompt-file")?));
            }
            "--image" => images.push(parse_str_flag(args, &mut i, "--image")?),
            "--max-tokens" => {
                max_tokens = parse_u64_flag(args, &mut i, "--max-tokens")? as usize;
            }
            "--max-seq-len" => {
                max_seq_len = Some(parse_context_tokens(args, &mut i)?);
            }
            "--draft-steps" => {
                draft_steps = parse_draft_steps_flag(args, &mut i)?;
            }
            "--draft-temp-scale" => {
                draft_temp_scale = Some(parse_draft_temp_scale_flag(args, &mut i)?);
            }
            "--prefill-chunk" => prefill_chunk = Some(parse_prefill_chunk_flag(args, &mut i)?),
            "--exact-prefill" => exact_prefill = true,
            "--fp8-dense" => fp8_dense = true,
            "--fp8-trunk" => fp8_trunk = true,
            "--drafter" => {
                parse_drafter_flag(args, &mut i, &mut drafter_choice)?;
                use_spec = true;
            }
            "--temperature" => {
                sampling.temperature = parse_f32_flag(args, &mut i, "--temperature")?
            }
            "--top-p" => sampling.top_p = parse_f32_flag(args, &mut i, "--top-p")?,
            "--top-k" => sampling.top_k = parse_u64_flag(args, &mut i, "--top-k")? as usize,
            "--min-p" => {
                let v = parse_f32_flag(args, &mut i, "--min-p")?;
                if !v.is_finite() || !(0.0..=1.0).contains(&v) {
                    return Err("--min-p must be between 0 and 1".into());
                }
                sampling.min_p = v;
            }
            "--presence-penalty" => {
                let v = parse_f32_flag(args, &mut i, "--presence-penalty")?;
                if !v.is_finite() || !(-2.0..=2.0).contains(&v) {
                    return Err("--presence-penalty must be between -2 and 2".into());
                }
                sampling.presence_penalty = v;
            }
            "--repetition-penalty" => {
                let v = parse_f32_flag(args, &mut i, "--repetition-penalty")?;
                if !v.is_finite() || v <= 0.0 || v > 4.0 {
                    return Err("--repetition-penalty must be greater than 0 and at most 4".into());
                }
                sampling.repetition_penalty = v;
            }
            "--seed" => sampling.seed = Some(parse_u64_flag(args, &mut i, "--seed")?),
            "--stop" => sampling.stop.push(parse_str_flag(args, &mut i, "--stop")?),
            "--reasoning-effort" => {
                let s = parse_str_flag(args, &mut i, "--reasoning-effort")?;
                reasoning_effort = Some(parse_reasoning_effort_str(&s)?);
                reasoning_raw = Some(s);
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
            "--mode" => exec_mode = parse_mode_flag(args, &mut i)?,
            "--prefix-slots" => {
                muse_prefix_slots = if args.get(i + 1).is_some_and(|v| v == "auto") {
                    i += 1;
                    None
                } else {
                    Some(parse_u64_flag(args, &mut i, "--prefix-slots")? as usize)
                };
            }
            "--ssd-cache-dir" => {
                muse_ssd_dir = Some(PathBuf::from(parse_str_flag(args, &mut i, "--ssd-cache-dir")?))
            }
            "--ssd-cache-gb" => {
                muse_ssd_bytes = Some(parse_ssd_gib(&parse_str_flag(args, &mut i, "--ssd-cache-gb")?)?)
            }
            "--save-checkpoint" => {
                save_checkpoint = Some(parse_str_flag(args, &mut i, "--save-checkpoint")?);
            }
            "--restore-checkpoint" => {
                restore_checkpoint = Some(parse_str_flag(args, &mut i, "--restore-checkpoint")?);
            }
            "--nvfp4-kv" => nvfp4_kv = true,
            "--show-thinking" => show_thinking = true,
            "--system" => system = Some(parse_str_flag(args, &mut i, "--system")?),
            "--json-schema" => json_schema = Some(parse_str_flag(args, &mut i, "--json-schema")?),
            "--spec" => use_spec = true,
            "-h" | "--help" => {
                println!("{RUN_USAGE}\n\n{NEMOCHONK_HELP}");
                println!(
                    "Muse Glimmer feature dump: --dump-dflash-features requires --drafter dflash2 (or an assistant checkpoint path), teacher-forces --prompt, --prompt-file or --dump-corpus JSONL lines ({{\"text\": \"...\"}} or {{\"token_ids\": [...]}}), resets KV per document, and writes atomic BAREDF2 v1 shards + manifest.json with taps [1, 13, 25, 37, 49] and post-softcap FP32 top-k logits."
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

    vmm.apply()?;
    apply_draft_temp_scale(draft_temp_scale);
    if prompt_file.is_some() && prompt_given {
        return Err("--prompt and --prompt-file cannot be combined".into());
    }
    dump_flags.validate_common()?;
    let (save_checkpoint, _restore_parsed) = chat_checkpoints::parse_run_checkpoint_flags(
        save_checkpoint.as_deref(),
        restore_checkpoint.as_deref(),
    )?;
    if let Some(path) = &prompt_file {
        prompt = std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
    }
    let model_spec = model_dir.ok_or_else(|| String::from("usage: bare run <model_dir_or_hf_repo> ..."))?;
    let (dir, kind) = resolve_decode_model(&model_spec, &drafter_choice, use_spec, mtp)?;
    if kind != ModelKind::MuseGlimmer && dump_flags.requested() {
        return Err("--dump-dflash-features requires Muse Glimmer".into());
    }
    if kind == ModelKind::MuseGlimmer {
        dump_flags.validate(prompt_given, prompt_file.as_deref())?;
    }
    check_model_flags(kind, draft_steps, adapter.as_deref())?;
    check_qwen4_shortlist(kind, shortlist.len, shortlist.disabled)?;
    if fp8_trunk && kind != ModelKind::NemoChonk {
        return Err("--fp8-trunk requires NemoChonk".into());
    }
    codrafter.check_model(kind)?;
    check_codrafter(use_codrafter, kind)?;
    nemochonk_flags.check_model(kind == ModelKind::NemoChonk)?;
    muse_glimmer_cli::check_verify_width(verify_width, kind)?;
    if kind == ModelKind::MuseGlimmer {
        muse_glimmer_cli::check_flags(args, use_spec)?;
        if raw_prompt
            && (system.is_some() || reasoning_effort.is_some() || json_schema.is_some() || !images.is_empty())
        {
            return Err("--system, --reasoning-effort, --json-schema and --image require a chat prompt".into());
        }
        if let Some(value) = reasoning_effort {
            muse_glimmer_cli::effort_name(value)?;
        }
        let mut request = muse_glimmer_cli::prompt(prompt, !raw_prompt, system, reasoning_effort, max_tokens);
        if let Some(spec) = &json_schema {
            request.response_format = muse_glimmer_cli::schema_format(spec)?;
        }
        request.image_urls = images.into_iter().map(muse_glimmer_cli::fetch_image).collect::<Result<_, _>>()?;
        let draft = muse_glimmer_cli::assistant(&drafter_choice, draft_steps, &dir);
        let ssd = if muse_ssd_dir.is_none() && muse_ssd_bytes.is_none() {
            None
        } else {
            let path = muse_ssd_dir.clone().or_else(ssd_dir_from_env).ok_or(
                "SSD cache options require --ssd-cache-dir or BARE_SSD_CACHE_DIR",
            )?;
            Some(SsdCacheConfig::new(path, muse_ssd_bytes.unwrap_or_else(ssd_budget_from_env)))
        };
        let options = muse_options(
            exec_mode,
            max_seq_len,
            mem_cfg,
            muse_prefix_slots,
            ssd,
            &shortlist,
            nvfp4_kv,
            show_thinking,
            prefill_chunk,
            adapter,
            codrafter,
            use_codrafter,
            verify_width,
        );
        options.validate()?;
        if let Some(dump) = dump_flags.config() {
            let request = if dump.corpus.is_some() { None } else { Some(request) };
            return muse_glimmer_cli::dump_features(&dir, options, draft, dump, request);
        }
        if save_checkpoint.is_some() || restore_checkpoint.is_some() {
            return muse_glimmer_cli::run_with_checkpoints(
                &dir,
                options,
                draft,
                request,
                &sampling,
                muse_glimmer_cli::RunCheckpoints {
                    save_checkpoint,
                    restore_checkpoint,
                },
            );
        }
        return muse_glimmer_cli::run(&dir, options, draft, request, &sampling);
    }
    if kind == ModelKind::Qwen35 {
        if save_checkpoint.is_some() || restore_checkpoint.is_some() {
            return Err("--save-checkpoint and --restore-checkpoint require Muse Glimmer or Qwen4".into());
        }
        qwen35_flags.check()?;
        let accelerator = qwen_accelerator(&drafter_choice, use_spec, mtp)?;
        if raw_prompt && reasoning_effort.is_some() {
            return Err("--reasoning-effort requires a chat prompt".into());
        }
        return qwen35_cli::run(
            &dir,
            max_seq_len,
            mem_cfg,
            qwen35_cli::Prompt {
                text: &prompt,
                effort: (!raw_prompt).then(|| reasoning_effort.unwrap_or(0.9)),
            },
            max_tokens,
            &sampling,
            &accelerator,
        );
    }
    let reasoning_effort = reasoning_effort.unwrap_or(0.0);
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
        opts.exec_mode = exec_mode;
        let ssd = if muse_ssd_dir.is_none() && muse_ssd_bytes.is_none() {
            None
        } else {
            let path = muse_ssd_dir
                .clone()
                .or_else(ssd_dir_from_env)
                .ok_or("SSD cache options require --ssd-cache-dir or BARE_SSD_CACHE_DIR")?;
            Some(SsdCacheConfig::new(
                path,
                muse_ssd_bytes.unwrap_or_else(ssd_budget_from_env),
            ))
        };
        opts.ssd_cache = ssd;
        opts.save_checkpoint = save_checkpoint;
        opts.restore_checkpoint = restore_checkpoint;
        let req = qwen4_cli::RunRequest {
            prompt: prompt.clone(),
            raw: raw_prompt,
            max_tokens,
        };
        return qwen4_cli::run_qwen4(&dir, &opts, &req);
    }
    if kind == ModelKind::Qwen3Moe {
        if save_checkpoint.is_some() || restore_checkpoint.is_some() {
            return Err("--save-checkpoint and --restore-checkpoint require Muse Glimmer or Qwen4".into());
        }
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
    if kind == ModelKind::NemoChonk {
        if !images.is_empty() {
            return Err(
                "NemoChonk vision/image inputs are not supported in BARE text-only v1".into(),
            );
        }
        if save_checkpoint.is_some() || restore_checkpoint.is_some() {
            return Err("--save-checkpoint and --restore-checkpoint require Muse Glimmer or Qwen4".into());
        }
        if fp8_dense {
            return Err("--fp8-dense does not apply to NemoChonk; use --fp8-trunk".into());
        }
        let modes = nemochonk_modes(
            exec_mode, &nemochonk_flags, &drafter_choice, no_mtp, fp8_trunk, use_codrafter, draft_steps,
        )?;
        let ssd = if muse_ssd_dir.is_none() && muse_ssd_bytes.is_none() {
            None
        } else {
            let path = muse_ssd_dir
                .clone()
                .or_else(ssd_dir_from_env)
                .ok_or("SSD cache options require --ssd-cache-dir or BARE_SSD_CACHE_DIR")?;
            Some(SsdCacheConfig::new(
                path,
                muse_ssd_bytes.unwrap_or_else(ssd_budget_from_env),
            ))
        };
        let opts = nemochonk_opts(
            max_seq_len,
            &mem_cfg,
            modes,
            muse_prefix_slots,
            ssd,
            nemochonk_cli::parse_reasoning_effort(reasoning_raw.as_deref())?,
            system,
            json_schema,
            0,
            1,
            shortlist.len,
            shortlist.disabled,
        );
        let req = nemochonk_cli::RunRequest {
            prompt: &prompt,
            raw: raw_prompt,
            max_tokens,
            sampling: &sampling,
        };
        return nemochonk_cli::run_nemochonk(&dir, &opts, &req);
    }
    if fp8_trunk {
        return Err("--fp8-trunk requires NemoChonk".into());
    }
    if save_checkpoint.is_some() || restore_checkpoint.is_some() {
        return Err("--save-checkpoint and --restore-checkpoint require Muse Glimmer or Qwen4".into());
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

const BENCH_HELP: &str = "\
bare bench [<model>] — Benchmark a running HTTP server or a locally loaded model.

USAGE
    bare bench [--url <http://host:port[/v1]>] [--api-key <key>] [--model <id>]
               [--tokens <N>] [--warmup <N>] [--iters <N>] [--prompt <text>]
               [--ctx <2k,8k,32k,64k,128k>] [--max-ctx <N>]
               [--reasoning-effort <level>] [--json [<file>]] [--json-out <file>] [--no-color]
    bare bench <model_dir_or_hf_repo> [--tokens <N>] [--warmup <N>] [--iters <N>]
               [--max-seq-len <N>] [--draft-steps <auto|1..=7> (Muse Glimmer: 1..=15)]
               [--prefill-chunk <1..=4096>] [--exact-prefill] [--prompt <text>] [--prompt-file <path>]
               [--chat [--reasoning-effort <level>]] [--mtp <1..=3> (qwen3_5)]
               [--spec | --drafter <dflash2|dspark|solospec[:dir]|path|mtp|none>] [--fp8-dense] [--mode <exact|fast>]
               [--draft-temp-scale <0.05..=2.0>]
               [--drafter-dir <path>] [--fp8-trunk] [--fp8-gdp (experimental)] [--fp8-lm-head | --no-fp8-lm-head] [--codrafter] [--eval-nll] (NemoChonk)
               [--shortlist-len <N> (default: 65536 Qwen4, 131072 Inkling, full 202048 head Muse Glimmer)]
               [--no-shortlist] [--verify-baseline (Inkling)]
               [--prefix-slots <auto|N>] [--nvfp4-kv] [--show-thinking] (Muse Glimmer)
               [--adapter <local-file> (Muse Glimmer projection)]
               [--workspace-index <path[,path]>] [--codrafter] [--codrafter-calib] [--no-codrafter] [--verify-width <16|32|48|64>] (Muse Glimmer)
               [--json-schema <spec>] [--lora [name=]path] [--default-lora <name>]
               [--lora-scale <f32>] [--lora-merge] [--ssd-cache-dir <path>] [--ssd-cache-gb <float>]
               [--max-mem-gb <N>] [--os-reserve-gb <N>] [--json] [--no-color]
               [--vmm-kv | --no-vmm-kv] [--vmm-shrink]

With no model path, benchmark running HTTP server(s). When --url and
BARE_CHAT_URL are omitted, discovers all local bare servers on ports
8080-8089 and benchmarks them sequentially (pass --model to target matching
server(s), or --url / BARE_CHAT_URL for a single endpoint). BARE_API_KEY or
--api-key authenticates. The model id comes from GET /v1/models unless --model
is set. Without --prompt, runs an uncached 2K prefill plus 256-token Code and
Prose decode suite (--tokens overrides the decode length). --ctx runs a cold,
uncached context sweep at exact prompt token sizes (k = 1024; integers also
accepted), decoding --tokens (default 256) at each size with 3 median iters
unless --iters is given. Sizes that exceed the context limit are SKIPPED.
Bare --json prints one BARE_BENCH_JSON line per server; --json <file> or
--json-out <file> writes a pretty-printed report (wrapped in a `servers` array
when multiple servers are benchmarked) to a file for charting.
SoloSpec reports accepted/proposed nodes (including siblings) and trees
across measured iterations only. For HTTP, select --drafter solospec at serve time.

BENCHMARK & ENERGY METHODOLOGY
    Every tok/s row reports the exact context window measured, `ctx start → end`,
    from the server's `usage` (prompt_tokens → prompt_tokens + completion_tokens).
    `GPU tok/J (NVML)` integrates NVML GPU energy (E1 - E0) strictly over the decode
    interval [t_first_token, t_finish] and divides decoded tokens by the accumulated
    GPU Joules. `GPU tok/J (snapshot)` is the older 1 Hz /telemetry/v1 diagnostic
    estimate, NOT time-integrated energy. Scope: on NVIDIA GB10 (DGX Spark), NVML
    measures GPU core power only; ARM CPU cores, LPDDR5X unified memory, NVMe
    storage, and PSU conversion losses are excluded.

Pass <model_dir_or_hf_repo> to load a standalone engine. --url, --api-key, and
--model apply only to the live-server form. Engine load flags apply only when a
model path is given. --json prints a BARE_BENCH_JSON line, whose `execution`
object names the mode (exact by default), dense precision and reordered ops.
--no-color and NO_COLOR disable ANSI styling.
";

fn is_local_engine_flag(flag: &str) -> bool {
    matches!(
        flag,
        "--fp8-dense"
            | "--fp8-trunk"
            | "--fp8-gdp"
            | "--fp8-lm-head"
            | "--no-fp8-lm-head"
            | "--draft-temp-scale"
            | "--drafter-dir"
            | "--mode"
            | "--mtp"
            | "-mtp"
            | "--no-mtp"
            | "--spec"
            | "--drafter"
            | "--exact-prefill"
            | "--prefill-chunk"
            | "--max-seq-len"
            | "--max-mem-gb"
            | "--os-reserve-gb"
            | "--verify-baseline"
            | "--adapter"
            | "--workspace-index"
            | "--codrafter"
            | "--codrafter-calib"
            | "--no-codrafter"
            | "--verify-width"
            | "--lora"
            | "--default-lora"
            | "--lora-scale"
            | "--lora-merge"
            | "--shortlist-len"
            | "--no-shortlist"
            | "--ssd-cache-dir"
            | "--draft-steps"
            | "--json-schema"
            | "--vmm-kv"
            | "--no-vmm-kv"
            | "--vmm-shrink"
    )
}

fn drafter_label(name: &'static str) -> &'static str {
    match name {
        "dflash2" => "DFlash2",
        "dspark" => "DSpark",
        other => other,
    }
}

fn run_bench(args: &[String]) -> Result<(), String> {
    let text = bench_output(args)?;
    print!("{text}");
    Ok(())
}

fn bench_output(args: &[String]) -> Result<String, String> {
    let mut adapter = None;
    let mut mtp = 0;
    let mut model_dir: Option<PathBuf> = None;
    let mut tokens: usize = 64;
    let mut tokens_set = false;
    let mut max_seq_len: Option<usize> = None;
    let mut draft_steps: usize = DRAFT_STEPS_AUTO;
    let mut prompt = String::from("The capital of France is");
    let mut prompt_set = false;
    let mut prompt_file: Option<PathBuf> = None;
    let mut eval_nll = false;
    let mut chat = false;
    let mut reasoning_raw: Option<String> = None;
    let mut prefill_chunk: Option<usize> = None;
    let mut exact_prefill = false;
    let mut fp8_dense = false;
    let mut fp8_trunk = false;
    let mut nemochonk_flags = nemochonk_cli::NemoChonkFlags::default();
    let mut exec_mode = ExecMode::default();
    let mut draft_temp_scale = None;
    let mut use_spec = false;
    let mut drafter_choice = DrafterChoice::Auto;
    let mut no_mtp = false;
    let mut mem_cfg = MemoryGuardConfig::default();
    let mut warmup: usize = 0;
    let mut iters: usize = 1;
    let mut iters_set = false;
    let mut ctx_sizes: Vec<usize> = Vec::new();
    let mut max_ctx: Option<usize> = None;
    let mut json_out: Option<String> = None;
    let mut shortlist = ShortlistFlags::default();
    let mut lora_flags = qwen4_cli::LoraFlags::default();
    let mut codrafter = CodrafterFlags::default();
    let mut use_codrafter = false;
    let mut verify_width = None;
    let mut vmm = vmm_cli::VmmFlags::default();
    let mut json_schema: Option<String> = None;
    let mut ssd_dir: Option<PathBuf> = None;
    let mut ssd_gb: Option<u64> = None;
    let mut muse_prefix_slots: Option<usize> = None;
    let mut nvfp4_kv = false;
    let mut show_thinking = false;
    let mut verify_baseline = false;
    let mut url: Option<String> = None;
    let mut api_key: Option<String> = None;
    let mut requested_model: Option<String> = None;
    let mut emit_json = false;
    let mut no_color = false;
    let mut local_only: Option<String> = None;

    let mut qwen35_flags = qwen35_cli::TargetOnlyFlags::default();
    let mut i = 0;
    while i < args.len() {
        qwen35_flags.observe(&args[i]);
        if is_local_engine_flag(args[i].as_str()) && local_only.is_none() {
            local_only = Some(args[i].clone());
        }
        if parse_adapter(&mut adapter, args, &mut i)?
            || shortlist.parse_flag(args, &mut i)?
            || lora_flags.parse_flag(args, &mut i)?
            || codrafter.parse_flag(args, &mut i)?
            || nemochonk_flags.parse_flag(args, &mut i)?
            || muse_glimmer_cli::parse_codrafter(&mut use_codrafter, &args[i])
            || muse_glimmer_cli::parse_verify_width(&mut verify_width, args, &mut i)?
            || vmm.parse_flag(&args[i])
        {
            i += 1;
            continue;
        }
        if args[i] == "--iters" {
            iters_set = true;
        }
        if parse_bench_timing_flag(args, &mut i, &mut warmup, &mut iters)? {
            i += 1;
            continue;
        }
        match args[i].as_str() {
            "--url" => url = Some(parse_str_flag(args, &mut i, "--url")?),
            "--api-key" => api_key = Some(parse_str_flag(args, &mut i, "--api-key")?),
            "--model" => requested_model = Some(parse_str_flag(args, &mut i, "--model")?),
            "--json" => {
                emit_json = true;
                // `--json <path>` writes a file; bare `--json` keeps the stdout JSON line.
                if let Some(next) = args.get(i + 1) {
                    let looks_like_model = Path::new(next).join("config.json").is_file();
                    if !next.starts_with('-') && !next.is_empty() && !looks_like_model {
                        json_out = Some(next.clone());
                        i += 1;
                    }
                }
            }
            "--json-out" => {
                json_out = Some(parse_str_flag(args, &mut i, "--json-out")?);
            }
            "--ctx" => {
                let value = parse_str_flag(args, &mut i, "--ctx")?;
                ctx_sizes.extend(bench_cli::parse_ctx_sizes(&value)?);
            }
            "--max-ctx" => {
                max_ctx = Some(parse_u64_flag(args, &mut i, "--max-ctx")? as usize);
            }
            "--no-color" => no_color = true,
            "--tokens" => {
                tokens = parse_u64_flag(args, &mut i, "--tokens")? as usize;
                tokens_set = true;
            }
            "--verify-baseline" => verify_baseline = true,
            "--mode" => exec_mode = parse_mode_flag(args, &mut i)?,
            "--json-schema" => json_schema = Some(parse_str_flag(args, &mut i, "--json-schema")?),
            "--ssd-cache-dir" => {
                ssd_dir = Some(PathBuf::from(parse_str_flag(
                    args,
                    &mut i,
                    "--ssd-cache-dir",
                )?))
            }
            "--ssd-cache-gb" => ssd_gb = Some(parse_ssd_gib(&parse_str_flag(args, &mut i, "--ssd-cache-gb")?)?),
            "--prefix-slots" => {
                muse_prefix_slots = if args.get(i + 1).is_some_and(|v| v == "auto") {
                    i += 1;
                    None
                } else {
                    Some(parse_u64_flag(args, &mut i, "--prefix-slots")? as usize)
                };
            }
            "--nvfp4-kv" => nvfp4_kv = true,
            "--show-thinking" => show_thinking = true,
            "--mtp" | "-mtp" => mtp = parse_mtp_flag(args, &mut i)?,
            "--no-mtp" => no_mtp = true,
            "--max-seq-len" => {
                max_seq_len = Some(parse_context_tokens(args, &mut i)?);
            }
            "--draft-steps" => {
                draft_steps = parse_draft_steps_flag(args, &mut i)?;
            }
            "--draft-temp-scale" => {
                draft_temp_scale = Some(parse_draft_temp_scale_flag(args, &mut i)?);
            }
            "--prefill-chunk" => prefill_chunk = Some(parse_prefill_chunk_flag(args, &mut i)?),
            "--exact-prefill" => exact_prefill = true,
            "--fp8-dense" => fp8_dense = true,
            "--fp8-trunk" => fp8_trunk = true,
            "--drafter" => {
                parse_drafter_flag(args, &mut i, &mut drafter_choice)?;
                use_spec = true;
            }
            "--prompt" => {
                prompt = parse_str_flag(args, &mut i, "--prompt")?;
                prompt_set = true;
            }
            "--prompt-file" => {
                if prompt_file.is_some() {
                    return Err("--prompt-file may be specified only once".into());
                }
                prompt_file = Some(PathBuf::from(parse_str_flag(args, &mut i, "--prompt-file")?));
            }
            "--eval-nll" => eval_nll = true,
            "--chat" => chat = true,
            "--reasoning-effort" => {
                reasoning_raw = Some(parse_str_flag(args, &mut i, "--reasoning-effort")?);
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
            "-h" | "--help" => return Ok(format!("{BENCH_HELP}\n{NEMOCHONK_HELP}\n")),
            other if !other.starts_with('-') && model_dir.is_none() => {
                model_dir = Some(PathBuf::from(other));
            }
            other => return Err(format!("unexpected argument for `bare bench`: {other}")),
        }
        i += 1;
    }

    vmm.apply()?;
    apply_draft_temp_scale(draft_temp_scale);
    let presentation = bench_cli::Presentation {
        json: emit_json,
        no_color,
    };
    if model_dir.is_none() {
        if eval_nll {
            return Err("--eval-nll requires a local NemoChonk model path".into());
        }
        if prompt_file.is_some() {
            return Err("--prompt-file requires a local model path".into());
        }
        if let Some(flag) = local_only {
            return Err(format!(
                "usage: bare bench <model_dir_or_hf_repo> is required for {flag}. Live-server bare bench benchmarks the running server as configured; pass a model path to run a standalone engine benchmark."
            ));
        }
        if !ctx_sizes.is_empty() && prompt_set {
            return Err("--ctx cannot be combined with --prompt".to_owned());
        }
        // Sweeps default to 3 median iterations unless --iters was given explicitly.
        let sweep_iters = if !ctx_sizes.is_empty() && !iters_set {
            3
        } else {
            iters
        };
        if !tokens_set {
            tokens = bench_cli::HTTP_DEFAULT_TOKENS;
        }
        if let Some(value) = &reasoning_raw {
            parse_reasoning_effort_str(value)?;
        }
        let explicit_url = url.filter(|value| !value.is_empty()).or_else(|| {
            env::var("BARE_CHAT_URL")
                .ok()
                .filter(|value| !value.is_empty())
        });
        let resolved_key = api_key.filter(|value| !value.is_empty()).or_else(|| {
            env::var("BARE_API_KEY")
                .ok()
                .filter(|value| !value.is_empty())
        });
        let requested_model = requested_model.filter(|value| !value.is_empty());
        let targets = bench_cli::resolve_http_targets(
            explicit_url,
            resolved_key.as_deref(),
            requested_model,
        )?;
        let opts = bench_cli::HttpBench {
            url: targets[0].url.clone(),
            api_key: resolved_key,
            model: targets[0].model.clone(),
            prompt: prompt_set.then_some(prompt),
            ctx_sizes,
            max_ctx,
            tokens,
            warmup,
            iters: sweep_iters,
            reasoning_effort: reasoning_raw,
            json: emit_json,
            json_out,
        };
        let views = bench_cli::benchmark_http_targets(&opts, &targets)?;
        return Ok(bench_cli::format_reports(
            &views,
            bench_cli::color_enabled(no_color),
            bench_cli::terminal_cols(),
        ));
    }
    if url.is_some() || api_key.is_some() || requested_model.is_some() {
        let flag = if url.is_some() {
            "--url"
        } else if api_key.is_some() {
            "--api-key"
        } else {
            "--model"
        };
        return Err(format!(
            "{flag} cannot be combined with <model_dir_or_hf_repo>. Omit the model path to benchmark the running server."
        ));
    }
    if !ctx_sizes.is_empty() || max_ctx.is_some() {
        let flag = if !ctx_sizes.is_empty() {
            "--ctx"
        } else {
            "--max-ctx"
        };
        return Err(format!(
            "{flag} requires the running-server form of bare bench (omit <model_dir_or_hf_repo>)."
        ));
    }
    if !chat && reasoning_raw.is_some() {
        return Err("--reasoning-effort requires --chat in bare bench".into());
    }
    let reasoning_effort = reasoning_raw
        .as_deref()
        .map(parse_reasoning_effort_str)
        .transpose()?
        .unwrap_or(0.9);
    if prompt_set && prompt_file.is_some() {
        return Err("--prompt and --prompt-file cannot be combined".into());
    }
    if let Some(path) = &prompt_file {
        prompt = std::fs::read_to_string(path)
            .map_err(|e| format!("failed to read --prompt-file {}: {e}", path.display()))?;
    }
    let model_spec = model_dir.expect("model path is set");
    let (dir, kind) = resolve_decode_model(&model_spec, &drafter_choice, use_spec, mtp)?;
    if eval_nll && kind != ModelKind::NemoChonk {
        return Err("--eval-nll requires NemoChonk".into());
    }
    check_model_flags(kind, draft_steps, adapter.as_deref())?;
    check_qwen4_shortlist(kind, shortlist.len, shortlist.disabled)?;
    if fp8_trunk && kind != ModelKind::NemoChonk {
        return Err("--fp8-trunk requires NemoChonk".into());
    }
    codrafter.check_model(kind)?;
    check_codrafter(use_codrafter, kind)?;
    nemochonk_flags.check_model(kind == ModelKind::NemoChonk)?;
    muse_glimmer_cli::check_verify_width(verify_width, kind)?;
    if kind == ModelKind::MuseGlimmer {
        muse_glimmer_cli::check_flags(args, use_spec)?;
        if reasoning_raw.is_some() {
            muse_glimmer_cli::effort_name(reasoning_effort)?;
        }
        let request = muse_glimmer_cli::prompt(prompt, chat, None, reasoning_raw.map(|_| reasoning_effort), tokens);
        let draft = muse_glimmer_cli::assistant(&drafter_choice, draft_steps, &dir);
        let ssd = ssd_dir.as_ref().map(|dir| SsdCacheConfig::new(dir.clone(), ssd_gb.unwrap_or_else(ssd_budget_from_env)));
        let options = muse_options(
            exec_mode,
            max_seq_len,
            mem_cfg,
            muse_prefix_slots,
            ssd,
            &shortlist,
            nvfp4_kv,
            show_thinking,
            prefill_chunk,
            adapter,
            codrafter,
            use_codrafter,
            verify_width,
        );
        options.validate()?;
        return muse_glimmer_cli::bench(&dir, options, draft, request, qwen35_cli::BenchOptions {
            tokens, warmup, iters: iters.max(1), presentation, json_out: json_out.as_deref(), model: &model_spec,
        });
    }
    if kind == ModelKind::Qwen35 {
        qwen35_flags.check()?;
        let accelerator = qwen_accelerator(&drafter_choice, use_spec, mtp)?;
        return qwen35_cli::bench(
            &dir,
            max_seq_len,
            mem_cfg,
            qwen35_cli::Prompt {
                text: &prompt,
                effort: chat.then_some(reasoning_effort),
            },
            &accelerator,
            qwen35_cli::BenchOptions {
                tokens,
                warmup,
                iters: iters.max(1),
                presentation,
                json_out: json_out.as_deref(),
                model: &model_spec,
            },
        );
    }
    if is_qwen4_dir(&dir) {
        if verify_baseline {
            return Err("--verify-baseline is not supported for Qwen4; --drafter dflash2 exercises the verify path".into());
        }
        let mut opts = qwen4_cli_opts(
            fp8_dense,
            use_spec,
            &drafter_choice,
            max_seq_len,
            1,
            &mem_cfg,
            None,
        );
        opts.exec_mode = exec_mode;
        opts.warmup = warmup;
        opts.iters = iters;
        opts.shortlist_len = shortlist.for_qwen4();
        opts.no_shortlist = shortlist.disabled;
        opts.json_schema = json_schema;
        opts.draft_steps = draft_steps;
        opts.lora_flags = lora_flags;
        opts.reasoning_effort = Some(reasoning_effort.to_string());
        opts.ssd_cache = ssd_dir.map(|dir| SsdCacheConfig::new(dir, ssd_gb.unwrap_or_else(ssd_budget_from_env)));
        let req = qwen4_cli::RunRequest {
            prompt: prompt.clone(),
            raw: !chat,
            max_tokens: tokens,
        };
        return qwen4_cli::bench_qwen4(&dir, &opts, &req, presentation);
    }
    if kind == ModelKind::Qwen3Moe {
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
        return qwen_cli::run_bench(&dir, opts, &prompt, tokens, presentation);
    }
    if kind == ModelKind::NemoChonk {
        if fp8_dense {
            return Err("--fp8-dense does not apply to NemoChonk; use --fp8-trunk".into());
        }
        let modes = nemochonk_modes(
            exec_mode, &nemochonk_flags, &drafter_choice, no_mtp, fp8_trunk, use_codrafter, draft_steps,
        )?;
        let ssd = ssd_dir.map(|dir| SsdCacheConfig::new(dir, ssd_gb.unwrap_or_else(ssd_budget_from_env)));
        let effort = if chat {
            nemochonk_cli::parse_reasoning_effort(reasoning_raw.as_deref())?
        } else {
            bare_model::NemoChonkReasoningEffort::None
        };
        let mut opts = nemochonk_opts(
            max_seq_len,
            &mem_cfg,
            modes,
            muse_prefix_slots,
            ssd,
            effort,
            None,
            json_schema,
            warmup,
            iters.max(1),
            shortlist.len,
            shortlist.disabled,
        );
        opts.eval_nll = eval_nll;
        let req = nemochonk_cli::RunRequest {
            prompt: &prompt,
            raw: !chat,
            max_tokens: tokens,
            sampling: &SamplingParams::default(),
        };
        return nemochonk_cli::bench_nemochonk(
            &dir,
            &opts,
            &req,
            presentation,
            json_out.as_deref(),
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
    let mut accepted_per_round = Vec::new();
    let mut generated = 0usize;
    let mut hashes: Vec<u64> = Vec::with_capacity(bench_iters);
    let mut samples = Vec::with_capacity(bench_iters);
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
            let prefill_tok_s =
                prompt_ids.len() as f64 / (gen.prefill_ms / 1000.0).max(f64::EPSILON);
            prefill_sum += prefill_tok_s;
            decode_sum += gen.decode_tok_s;
            decode_best = decode_best.max(gen.decode_tok_s);
            ttft_sum += gen.prefill_ms;
            mean_k_sum += gen.mean_draft_steps;
            accept_sum += gen.accept_rate_pct;
            accepted_per_round.extend(gen.accepted_per_round());
            generated += gen.token_ids.len();
            hashes.push(fnv1a_tokens(&gen.token_ids));
            samples.push(bench_cli::IterStat {
                solospec: None,
                prompt_tokens: prompt_ids.len(),
                cached_tokens: 0,
                output_tokens: gen.token_ids.len(),
                decode_tok_s: gen.decode_tok_s,
                ttft_ms: gen.prefill_ms,
                took_ms: gen.prefill_ms + gen.decode_ms,
                prefill_tok_s,
                accept_rate_pct: gen.accept_rate_pct,
                mean_k: gen.mean_draft_steps,
                decode_gpu_joules: None,
                decode_gpu_watts: None,
                gpu_tok_per_j: None,
                gpu_energy_method: None,
            });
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
        for _ in 0..bench_iters {
            engine.reset_caches()?;
            let gen = if verify_baseline {
                generate_target_verify_greedy(&mut engine, &prompt_ids, tokens)?
            } else {
                engine.generate_greedy(&prompt_ids, tokens)?
            };
            let prefill_tok_s =
                prompt_ids.len() as f64 / (gen.prefill_ms / 1000.0).max(f64::EPSILON);
            prefill_sum += prefill_tok_s;
            decode_sum += gen.decode_tok_s;
            decode_best = decode_best.max(gen.decode_tok_s);
            ttft_sum += gen.prefill_ms;
            generated += gen.token_ids.len();
            hashes.push(fnv1a_tokens(&gen.token_ids));
            samples.push(bench_cli::IterStat {
                solospec: None,
                prompt_tokens: prompt_ids.len(),
                cached_tokens: 0,
                output_tokens: gen.token_ids.len(),
                decode_tok_s: gen.decode_tok_s,
                ttft_ms: gen.prefill_ms,
                took_ms: gen.prefill_ms + gen.decode_ms,
                prefill_tok_s,
                accept_rate_pct: 0.0,
                mean_k: 0.0,
                decode_gpu_joules: None,
                decode_gpu_watts: None,
                gpu_tok_per_j: None,
                gpu_energy_method: None,
            });
        }
    }

    let n = bench_iters as f64;
    let output_hash = format!("{:016x}", hashes.last().copied().unwrap_or_default());
    let deterministic = hashes.windows(2).all(|pair| pair[0] == pair[1]);
    let mut json = serde_json::json!({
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
        "execution": execution_json(exec_mode, fp8_dense, false),
        "lora": lora_cfg.default_name(),
        "lora_merge": lora_cfg.merge,
        "lora_scale": lora_cfg.scale,
    });
    bench_cli::set_accepted_per_round(&mut json, &accepted_per_round);
    let mut tags = vec![exec_mode.as_str()];
    if fp8_dense {
        tags.push("fp8-dense");
    }
    if let Some(drafter) = dspark_opt.as_ref() {
        tags.push(drafter_label(drafter.name()));
    } else if verify_baseline {
        tags.push("verify-baseline");
    }
    let spec_on = use_spec && matches!(drafter_choice, DrafterChoice::Dflash2(_));
    Ok(bench_cli::render_local(bench_cli::LocalReport {
        model_id: bench_cli::path_label(&dir),
        mode_summary: bench_cli::join_mode("local", &tags, warmup, bench_iters),
        iterations: samples,
        cold_load_ms: load_ms,
        output_hash: Some(output_hash),
        provenance: bench_cli::local_provenance(&dir, spec_on),
        json,
        presentation,
    }))
}

fn response_schema(format: &ResponseFormat) -> Result<Option<Schema>, String> {
    match format {
        ResponseFormat::Text => Ok(None),
        ResponseFormat::JsonObject => Ok(Some(Schema::object())),
        ResponseFormat::JsonSchema(value) => Schema::compile(value).map(Some),
    }
}

/// The request's sampling knobs, including `top_k` and the repetition / presence penalties.
pub(crate) fn sampling_params(params: &GenerateParams) -> SamplingParams {
    SamplingParams {
        temperature: params.temperature,
        top_p: params.top_p,
        top_k: params.top_k,
        min_p: 0.0,
        presence_penalty: params.presence_penalty,
        repetition_penalty: params.repetition_penalty,
        seed: params.seed,
        stop: params.stop.clone(),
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
    tracer: Option<&Tracer<'_>>,
    on_event: &mut dyn FnMut(StreamEvent) -> bool,
) -> Result<GenerateStats, String> {
    let sampling = sampling_params(params);
    let started = Instant::now();
    let mut stats = GenerateStats {
        prompt_tokens,
        finish_reason: "length".into(),
        ..Default::default()
    };
    let vocab = engine.vocab_size();
    let mut logits = initial_logits.as_deref().unwrap_or_else(|| engine.logits());
    let mut pending = crate::qwen35_cli::StopText::default();
    let mut matched_stop = None;
    let mut last_token = None;
    for step in 0..params.max_tokens {
        let token = sampler.next(logits, vocab, &sampling)?;
        last_token = Some(token);
        stats.completion_tokens += 1;
        on_event(StreamEvent::OutputTokens(1));
        let event = match sampler.accept(token)? {
            StructuredEvent::Boundary => None,
            StructuredEvent::Reasoning(text) if !text.is_empty() => {
                Some(StreamEvent::Reasoning(text))
            }
            StructuredEvent::Content(text) if !text.is_empty() => {
                let (ready, stop) = pending.push(text, &params.stop);
                if let Some(delimiter) = stop {
                    matched_stop = Some(delimiter.to_owned());
                    stats.finish_reason = "stop".into();
                    if !ready.is_empty() {
                        stats.ttft_ms.get_or_insert_with(|| t_request.elapsed().as_secs_f64() * 1000.0);
                        let _ = on_event(StreamEvent::Content(ready));
                    }
                    break;
                }
                (!ready.is_empty()).then_some(StreamEvent::Content(ready))
            }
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
        if let Some(tracer) = tracer {
            tracer.token(token, false, on_event);
        }
        if matched_stop.is_some() {
            break;
        }
        if sampler.closed() {
            stats.finish_reason = "stop".into();
            break;
        }
        if step + 1 == params.max_tokens || engine.pos() >= engine.max_seq_len() {
            if sampler.complete() || last_token.is_some_and(|id| engine.is_stop_token(id)) {
                stats.finish_reason = "stop".into();
            }
            break;
        }
        logits = advance(engine, token)?;
    }
    if matched_stop.is_none() {
        let tail = std::mem::take(&mut pending.0);
        if !tail.is_empty() {
            stats
                .ttft_ms
                .get_or_insert_with(|| t_request.elapsed().as_secs_f64() * 1000.0);
            let _ = on_event(StreamEvent::Content(tail));
        }
    }
    if last_token.is_some_and(|id| engine.is_stop_token(id)) {
        stats.finish_reason = "stop".into();
    }
    stats.stop_sequence = matched_stop;
    stats.decode_tok_s =
        Some(stats.completion_tokens.saturating_sub(1) as f64 / started.elapsed().as_secs_f64());
    Ok(stats)
}

struct BareBackend {
    prefix: PrefixCache,
    v2: Option<qwen_cli::Checkpoints>,
    vision: Option<VisionEngine>,
    dspark: Option<SpecDrafter>,
    engine: InklingEngine,
    tokenizer: Arc<BareTokenizer>,
    model_id: String,
    model_dir: PathBuf,
    guard: MemoryGuard,
    draft_steps: usize,
    structured_vocab: std::sync::OnceLock<Result<TokenVocabulary, String>>,
    lora: qwen4_cli::LoraCliConfig,
    tap: Tap,
}

/// Splits the SSD cache of an Inkling-2 engine into the config of the v1 tier and that of the v2
/// store, of which at most one is set. The v2 page adapter cannot save the context of DFlash2.
fn inkling_ssd_configs(
    explicit: Option<SsdCacheConfig>,
    env: Option<SsdCacheConfig>,
    use_spec: bool,
    drafter: &DrafterChoice,
) -> (Option<SsdCacheConfig>, Option<SsdCacheConfig>) {
    let v2 = explicit.clone().or(env);
    if v2.is_some() && use_spec && matches!(drafter, DrafterChoice::Dflash2(_)) {
        eprintln!(
            "[inkling2] .bssd v2 checkpoints require target-only decoding or DSpark; with DFlash2 they are \
             disabled and only the legacy prefix cache uses the SSD directory"
        );
        return (explicit, None);
    }
    (None, v2)
}

/// What a checkpoint must share with this process to be restored.
fn inkling_identity(
    dir: &Path,
    exec_mode: ExecMode,
    exact_prefill: bool,
    fp8_dense: bool,
    native_moe: bool,
    dspark: bool,
    adapter_fp: AdapterFingerprint,
) -> Result<Inkling2CompatIdentity, String> {
    // The shared fingerprint covers the weights only if the checkpoint has a shard index.
    let checkpoint = bare_model::checkpoint_fingerprint(dir)?;
    let model_fingerprint = qwen35_cli::stamp_files(
        &format!("inkling2 {checkpoint:?}"),
        &[dir.join("model-00001-of-00001.safetensors")],
    )?;
    let drafter_fp = if dspark {
        qwen35_cli::stamp_files("dspark", &[dir.join("mtp.safetensors")])?
    } else {
        [0; 16]
    };
    let flags = [
        (fp8_dense, quant_flags::FP8_DENSE),
        (!exact_prefill, quant_flags::MMA_PREFILL),
        (native_moe, quant_flags::NATIVE_MOE),
        (dspark, quant_flags::HAS_DRAFTER),
    ];
    Ok(Inkling2CompatIdentity {
        model_fingerprint,
        exec_mode: if exact_prefill && exec_mode == ExecMode::Exact {
            ExecModeWire::Exact
        } else {
            ExecModeWire::Fast
        },
        quant_flags: flags.iter().filter(|(on, _)| *on).map(|(_, flag)| flag).sum(),
        sm_arch_code: muse_glimmer_cli::v2::SM_ARCH_CODE,
        adapter_fp,
        drafter_fp,
    })
}

/// The live conversation of an Inkling-2 engine and its DSpark drafter.
struct InklingLive<'a> {
    engine: &'a mut InklingEngine,
    dspark: Option<&'a mut DsparkEngine>,
}

impl<'a> InklingLive<'a> {
    /// There is no v2 store with DFlash2; see [`inkling_ssd_configs`].
    fn new(engine: &'a mut InklingEngine, drafter: &'a mut Option<SpecDrafter>) -> Self {
        let dspark = match drafter {
            Some(SpecDrafter::Dspark(dspark)) => Some(&mut **dspark),
            Some(SpecDrafter::Dflash2(_)) | None => None,
        };
        Self { engine, dspark }
    }
}

impl qwen_cli::LiveState for InklingLive<'_> {
    fn capacity(&self) -> usize {
        self.engine.max_seq_len()
    }
    fn vocab(&self) -> usize {
        self.engine.config().text_config.vocab_size
    }
    fn is_empty(&self) -> bool {
        self.engine.pos() == 0
    }
    fn reset(&mut self) -> Result<(), String> {
        self.engine.reset_caches()
    }
    fn reprefill(&mut self, tokens: &[u32]) -> Result<(), String> {
        let dspark = &mut self.dspark;
        self.engine.prefill_chunked(tokens, &[], |engine, pos, taps, count| match dspark {
            Some(dspark) => dspark.commit_context(engine, taps, pos, count),
            None => Ok(()),
        })?;
        Ok(())
    }
    fn lend<T>(
        &mut self,
        id: &Inkling2CompatIdentity,
        meta: &mut PageMetaTable,
        sampler: Option<SamplerWire>,
        op: impl FnOnce(&mut dyn HybridPageSource) -> T,
    ) -> Result<T, String> {
        let adapter = Inkling2HybridAdapter::new(self.engine, self.dspark.as_deref_mut(), id)?;
        qwen_cli::lend_adapter(adapter, meta, sampler, op)
    }
}

/// Whether the live conversation is text that the active LoRA adapter computed, which is all
/// that a checkpoint can hold.
fn inkling_live_is_text(engine: &InklingEngine) -> bool {
    engine.ssd_live().is_some_and(|(_, mut tokens)| {
        // Reuse requires a strict extension.
        tokens.push(0);
        engine.prefix_reuse_len(&tokens, false) > 0
    })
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
    pending: crate::qwen35_cli::StopText,
    matched_stop: Option<String>,
    last_eos: bool,
    t_req: Instant,
    t_dec: Instant,
    ttft_ms: Option<f64>,
    emitted: usize,
    stopped_by_seq: bool,
    /// Batched lanes don't draft.
    tracer: Tracer<'static>,
}

impl MultiLaneBareBackend {
    /// `emit_lane_text`, with the token's part in the X-Ray.
    fn emit_lane_token(
        tokenizer: &BareTokenizer,
        lane: &mut ActiveHttpLane,
        job: &BatchRequest,
        tok: u32,
    ) -> bool {
        let running = Self::emit_lane_text(tokenizer, lane, job, tok);
        let in_tool = lane.parser.in_tool_call();
        lane.tracer.token(tok, in_tool, &mut |ev| job.event(lane.choice_idx, ev));
        running
    }

    fn emit_lane_text(
        tokenizer: &BareTokenizer,
        lane: &mut ActiveHttpLane,
        job: &BatchRequest,
        tok: u32,
    ) -> bool {
        let send = |ev: StreamEvent| {
            lane.tracer.observe(&ev);
            job.event(lane.choice_idx, ev)
        };
        if lane.ttft_ms.is_none() {
            lane.ttft_ms = Some(lane.t_req.elapsed().as_secs_f64() * 1000.0);
        }
        lane.emitted += 1;
        job.event(lane.choice_idx, StreamEvent::OutputTokens(1));
        for ev in lane.parser.push_token(tok, tokenizer) {
            let mapped = match ev {
                ParsedDelta::Reasoning(r) => StreamEvent::Reasoning(r),
                ParsedDelta::Content(c) => {
                    let (ready, stop) = lane.pending.push(c, &lane.stops);
                    if let Some(delimiter) = stop {
                        lane.matched_stop = Some(delimiter.to_owned());
                        lane.stopped_by_seq = true;
                        if !ready.is_empty() && !send(StreamEvent::Content(ready)) {
                            return false;
                        }
                        return false;
                    }
                    if ready.is_empty() {
                        continue;
                    }
                    StreamEvent::Content(ready)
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
            if !send(mapped) {
                return false;
            }
        }
        !lane.stopped_by_seq
    }

    fn flush_lane_text(lane: &mut ActiveHttpLane, job: &BatchRequest) {
        if lane.matched_stop.is_some() {
            return;
        }
        let tail = std::mem::take(&mut lane.pending.0);
        if !tail.is_empty() {
            let _ = job.event(lane.choice_idx, StreamEvent::Content(tail));
        }
    }

    fn finish_lane(mut lane: ActiveHttpLane, job: &BatchRequest) {
        Self::flush_lane_text(&mut lane, job);
        let dec_s = lane.t_dec.elapsed().as_secs_f64();
        let decode_tok_s =
            (dec_s > 0.0 && lane.emitted > 1).then_some((lane.emitted - 1) as f64 / dec_s);
        let finish_reason = if lane.parser.saw_tool_call {
            "tool_calls"
        } else if lane.stopped_by_seq || lane.last_eos {
            "stop"
        } else if lane.emitted >= lane.max_tokens {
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
                stop_sequence: lane.matched_stop,
                ttft_ms: lane.ttft_ms,
                decode_tok_s,
                prefix_cache_hit: Some(false),
                ..Default::default()
            }),
        );
    }
}

// Checkpoint methods stay `Unsupported`: `InklingBatchEngine` owns a separate paged KV pool.
impl BatchInferenceBackend for MultiLaneBareBackend {
    fn set_xray_active(&mut self, active: Arc<AtomicUsize>) {
        InferenceBackend::set_xray_active(&mut self.inner, active);
    }

    fn reports_xray(&self) -> bool {
        true
    }

    fn set_prefill_counter(&mut self, counter: Arc<AtomicU64>) {
        InferenceBackend::set_prefill_counter(&mut self.inner, counter);
    }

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
        self.run_batch_joinable(jobs, &mut |_, _| None);
    }

    fn run_batch_joinable(
        &mut self,
        jobs: Vec<BatchRequest>,
        next: &mut dyn FnMut(&Self, Duration) -> Option<BatchRequest>,
    ) {
        let mut jobs = jobs;
        let mut pending_batch = VecDeque::new();
        let mut pending_solo = VecDeque::new();
        let mut active: Vec<ActiveHttpLane> = Vec::new();
        let mut used_lanes = false;
        let eos = self.inner.engine.config().eos_token_id;

        for job in std::mem::take(&mut jobs) {
            self.ingest_http_job(job, &mut jobs, &mut pending_batch, &mut pending_solo);
        }

        loop {
            // One text request keeps the solo path (prefix cache, drafter, SSD).
            // A second request that is already waiting moves both onto lanes.
            if !used_lanes && active.is_empty() && pending_batch.len() == 1 {
                if pending_solo.is_empty() {
                    if let Some(job) = next(self, Duration::ZERO) {
                        self.ingest_http_job(job, &mut jobs, &mut pending_batch, &mut pending_solo);
                        continue;
                    }
                }
                if pending_batch.len() == 1 {
                    pending_solo.push_front(pending_batch.pop_front().unwrap());
                    continue;
                }
            }

            while active.len() < self.max_lanes {
                let Some((job_idx, choice_idx)) = pending_batch.pop_front() else {
                    break;
                };
                if let Some(lane) = self.admit_http_lane(&jobs, job_idx, choice_idx, eos) {
                    used_lanes = true;
                    active.push(lane);
                }
            }

            if active.len() < self.max_lanes || (active.is_empty() && pending_solo.is_empty()) {
                let wait = if active.is_empty() && pending_batch.is_empty() && pending_solo.is_empty()
                {
                    Duration::from_millis(2)
                } else {
                    Duration::ZERO
                };
                if let Some(job) = next(self, wait) {
                    self.ingest_http_job(job, &mut jobs, &mut pending_batch, &mut pending_solo);
                    continue;
                }
            }

            if !active.is_empty() {
                let mut kept = Vec::with_capacity(active.len());
                for lane in active.drain(..) {
                    if jobs[lane.job_idx].is_cancelled() {
                        let _ = self.batch.release(lane.slot);
                        jobs[lane.job_idx].cancel_choice(lane.choice_idx);
                    } else {
                        kept.push(lane);
                    }
                }
                if kept.is_empty() {
                    continue;
                }
                if let Err(e) = self.batch.step(&mut self.inner.engine) {
                    for lane in kept {
                        let _ = self.batch.release(lane.slot);
                        let _ = jobs[lane.job_idx].finish(lane.choice_idx, Err(e.clone()));
                    }
                    active.clear();
                    continue;
                }
                for mut lane in kept {
                    let job = &jobs[lane.job_idx];
                    let seq = self.batch.lane(lane.slot).unwrap();
                    let tok = *seq.generated.last().unwrap();
                    let seq_done = seq.done;
                    lane.last_eos = tok == eos;
                    let keep_going =
                        Self::emit_lane_token(&self.inner.tokenizer, &mut lane, job, tok);
                    if !keep_going || seq_done {
                        let _ = self.batch.release(lane.slot);
                        if keep_going || lane.stopped_by_seq {
                            Self::finish_lane(lane, job);
                        } else {
                            job.cancel_choice(lane.choice_idx);
                        }
                    } else {
                        active.push(lane);
                    }
                }
                continue;
            }

            if let Some((job_idx, choice_idx)) = pending_solo.pop_front() {
                let job = &jobs[job_idx];
                if !job.dispatch_choice(choice_idx) {
                    continue;
                }
                let params = job.choice_params_cow(choice_idx);
                let result = self
                    .inner
                    .generate_stream(&params, &mut |ev| job.event(choice_idx, ev));
                let failed = result.is_err();
                let _ = job.finish(choice_idx, result);
                if !failed {
                    job.record_post_turn_spill(self.inner.after_turn());
                }
                continue;
            }

            if pending_batch.is_empty() {
                break;
            }
        }
    }
}

impl MultiLaneBareBackend {
    fn ingest_http_job(
        &mut self,
        job: BatchRequest,
        jobs: &mut Vec<BatchRequest>,
        pending_batch: &mut VecDeque<(usize, usize)>,
        pending_solo: &mut VecDeque<(usize, usize)>,
    ) {
        if job.count_only {
            job.finish_count(self.inner.count_tokens(&job.params));
            return;
        }
        job.defer_choices();
        let job_idx = jobs.len();
        for choice_idx in 0..job.choices {
            if job.is_cancelled() {
                break;
            }
            let params = job.choice_params_cow(choice_idx);
            if !params.response_format.is_structured() && params.image_urls.is_empty() {
                pending_batch.push_back((job_idx, choice_idx));
            } else {
                pending_solo.push_back((job_idx, choice_idx));
            }
        }
        jobs.push(job);
    }

    fn admit_http_lane(
        &mut self,
        jobs: &[BatchRequest],
        job_idx: usize,
        choice_idx: usize,
        eos: u32,
    ) -> Option<ActiveHttpLane> {
        let job = &jobs[job_idx];
        if !job.dispatch_choice(choice_idx) {
            return None;
        }
        let params = job.choice_params_cow(choice_idx);
        let t_req = Instant::now();
        let prompt_ids = match inkling_request_tokens(&self.inner.tokenizer, &params) {
            Ok(ids) if !ids.is_empty() => ids,
            Ok(_) => {
                let _ = job.finish(choice_idx, Err("prompt produced zero tokens".into()));
                return None;
            }
            Err(e) => {
                let _ = job.finish(choice_idx, Err(e));
                return None;
            }
        };
        let prompt_tokens = prompt_ids.len();
        if !job.event(
            choice_idx,
            StreamEvent::Start {
                prompt_tokens,
                cached_tokens: 0,
            },
        ) {
            job.cancel_choice(choice_idx);
            return None;
        }
        let (active_lora, _) = match qwen4_cli::resolve_lora_request(
            &self.inner.model_id,
            params.requested_model.as_deref(),
            &self.inner.lora,
        ) {
            Ok(resolved) => resolved,
            Err(e) => {
                let _ = job.finish(choice_idx, Err(e));
                return None;
            }
        };
        let sampling = sampling_params(&params);
        let max_new = params
            .max_tokens
            .min(self.inner.engine.max_seq_len().saturating_sub(prompt_tokens));
        if max_new == 0 {
            let _ = job.finish(
                choice_idx,
                Err(format!(
                    "prompt of {prompt_tokens} tokens leaves no room in max_seq_len {}",
                    self.inner.engine.max_seq_len()
                )),
            );
            return None;
        }
        if job.is_cancelled() {
            job.cancel_choice(choice_idx);
            return None;
        }
        let slot = match self.batch.admit_sampled_with_lora(
            &mut self.inner.engine,
            &prompt_ids,
            max_new,
            sampling,
            active_lora.as_deref(),
        ) {
            Ok(s) => s,
            Err(e) => {
                let _ = job.finish(choice_idx, Err(e));
                return None;
            }
        };
        let first_tok = self.batch.lane(slot).unwrap().generated[0];
        let seq_done = self.batch.lane(slot).unwrap().done;
        let mut lane = ActiveHttpLane {
            slot,
            job_idx,
            choice_idx,
            prompt_tokens,
            max_tokens: max_new,
            stops: params.stop.clone(),
            parser: InklingStreamParser::for_prompt(params.is_chat, &prompt_ids),
            pending: crate::qwen35_cli::StopText::default(),
            matched_stop: None,
            last_eos: first_tok == eos,
            t_req,
            t_dec: Instant::now(),
            ttft_ms: None,
            emitted: 0,
            stopped_by_seq: false,
            tracer: {
                let tokenizer = Arc::clone(&self.inner.tokenizer);
                Tracer::plain(&self.inner.tap, move |ids| {
                    tokenizer.decode(ids, false).ok()
                })
            },
        };
        let keep_going = Self::emit_lane_token(&self.inner.tokenizer, &mut lane, job, first_tok);
        if !keep_going || seq_done {
            let _ = self.batch.release(slot);
            if keep_going || lane.stopped_by_seq {
                Self::finish_lane(lane, job);
            } else {
                job.cancel_choice(lane.choice_idx);
            }
            None
        } else {
            lane.t_dec = Instant::now();
            Some(lane)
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
    mut progress: impl FnMut(usize) -> bool,
) -> Result<bool, String> {
    let mut cancelled = false;
    let result = engine.prefill_chunked(tokens, visual_spans, |engine, pos, taps, count| {
        if let Some(drafter) = drafter.as_mut() {
            drafter.commit_context(engine, taps, pos, count)?;
        }
        if !progress(count) {
            cancelled = true;
            return Err(String::from("request cancelled"));
        }
        Ok(())
    });
    if cancelled {
        return Ok(false);
    }
    result?;
    Ok(true)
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

fn log_prefix_cache(pick: bare_model::PrefixPick, prompt_tokens: usize) {
    if serve_cli::display_owns_stderr() {
        return;
    }
    let reuse = pick.reuse;
    if let Some(i) = pick.restored_slot {
        eprintln!("[prefix-cache] restored slot {i}: reused {reuse} / {prompt_tokens} tokens");
    } else if reuse > 0 {
        eprintln!("[prefix-cache] reused {reuse} / {prompt_tokens} tokens");
    } else if let Some(i) = pick.evicted_slot {
        eprintln!("[prefix-cache] miss: stored previous conversation in slot {i}");
    }
}

impl InferenceBackend for BareBackend {
    fn after_turn(&mut self) -> bool {
        let Some(v2) = &mut self.v2 else { return false };
        v2.after_turn(&mut InklingLive::new(&mut self.engine, &mut self.dspark))
    }

    fn save_checkpoint(
        &mut self,
        req: &SaveCheckpointRequest,
    ) -> Result<SaveCheckpointResponse, CheckpointError> {
        let v2 = qwen_cli::enabled(self.v2.as_mut())?;
        if self.engine.pos() > 0 && !inkling_live_is_text(&self.engine) {
            return Err(CheckpointError::Incompatible(
                "the conversation has images or belongs to another LoRA adapter".into(),
            ));
        }
        v2.save(&mut InklingLive::new(&mut self.engine, &mut self.dspark), req)
    }

    fn restore_checkpoint(
        &mut self,
        req: &RestoreCheckpointRequest,
    ) -> Result<RestoreCheckpointResponse, CheckpointError> {
        let v2 = qwen_cli::enabled(self.v2.as_mut())?;
        self.engine.ctx().set_current().map_err(|e| CheckpointError::Io(e.to_string()))?;
        if !inkling_live_is_text(&self.engine) {
            // Nothing can continue this conversation under the active adapter. Move it to a RAM
            // slot, which also tags the live state that is restored next with that adapter.
            v2.forget_live();
            self.prefix
                .prepare(&mut self.engine, self.dspark.as_mut(), &[], false)
                .map_err(CheckpointError::Io)?;
        }
        v2.restore(&mut InklingLive::new(&mut self.engine, &mut self.dspark), req)
    }

    fn list_checkpoints(&self) -> Result<Vec<CheckpointSummaryDto>, CheckpointError> {
        qwen_cli::enabled(self.v2.as_ref())?.list_checkpoints()
    }

    fn verify_checkpoint(
        &self,
        sel: &CheckpointSelectorDto,
    ) -> Result<VerifyCheckpointResponse, CheckpointError> {
        qwen_cli::enabled(self.v2.as_ref())?.verify_checkpoint(sel)
    }

    fn unpin_checkpoint(&mut self, sel: &CheckpointSelectorDto) -> Result<(), CheckpointError> {
        qwen_cli::enabled(self.v2.as_mut())?.unpin_checkpoint(sel)
    }

    fn set_xray_active(&mut self, active: Arc<AtomicUsize>) {
        self.tap = Tap::new(active);
        if let Some(drafter) = &mut self.dspark {
            drafter.set_xray(self.tap.clone());
        }
    }

    fn reports_xray(&self) -> bool {
        true
    }

    fn set_prefill_counter(&mut self, counter: Arc<AtomicU64>) {
        self.engine.set_prefill_counter(counter);
    }

    fn validate_response_format(format: &ResponseFormat) -> Result<(), String> {
        response_schema(format).map(|_| ())
    }

    fn model_id(&self) -> &str {
        &self.model_id
    }

    fn vmm_stats(&self) -> Option<bare_server::VmmMetricsSnapshot> {
        let s = self.engine.vmm_stats();
        Some(bare_server::VmmMetricsSnapshot {
            reserved_virtual_bytes: s.reserved_bytes as u64,
            committed_physical_bytes: s.committed_bytes as u64,
            peak_committed_bytes: s.peak_committed_bytes as u64,
            denied_total: self.engine.vmm_denied_total(),
        })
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
        if let Some(v2) = &mut self.v2 {
            v2.switch_adapter(fp);
        }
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

        let max_new = params
            .max_tokens
            .min(self.engine.max_seq_len().saturating_sub(prompt_tokens));
        if max_new == 0 {
            return Err(format!(
                "prompt of {prompt_tokens} tokens leaves no room in max_seq_len {}",
                self.engine.max_seq_len()
            ));
        }

        let visual = !vis_spans.is_empty();
        let live_reuse = self.engine.prefix_reuse_len(&prompt_ids, visual);
        if let Some(v2) = &mut self.v2 {
            v2.begin_turn(live_reuse, params.choice_index);
        }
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
        if let Some(v2) = &mut self.v2 {
            if !visual && params.choice_index == 0 {
                let live = &mut InklingLive::new(&mut self.engine, &mut self.dspark);
                v2.extend_pick(live, &prompt_ids, live_reuse, &mut pick)?;
            }
            // Only greedy replies have a sampler to save, and those continue without it.
            v2.clear_resume();
        }
        let reuse = pick.reuse;
        log_prefix_cache(pick, prompt_tokens);
        let sampling = sampling_params(params);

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
        let has_ssd = self.v2.is_some() || self.prefix.ssd_tier().is_some();
        if !visual && params.choice_index == 0 && has_ssd {
            if let Some(boundary) = inkling_message_boundary(&self.tokenizer, params, &prompt_ids)?
            {
                let history = &prompt_ids[..boundary];
                let missing = boundary >= prefilled
                    && match &mut self.v2 {
                        Some(v2) => {
                            let live = &mut InklingLive::new(&mut self.engine, &mut self.dspark);
                            boundary > 0 && !v2.holds(live, history)
                        }
                        None => self.prefix.needs_checkpoint(history),
                    };
                if missing {
                    if prefilled < boundary {
                        if !prefill_inkling_prefix(
                            &mut self.engine,
                            &mut self.dspark,
                            &prompt_ids[prefilled..boundary],
                            &[],
                            |n| on_event(StreamEvent::PrefillTokens(n)),
                        )? {
                            return Ok(GenerateStats {
                                prompt_tokens,
                                cached_tokens: reuse,
                                ssd_spilled: pick.ssd_spilled,
                                ssd_restored: pick.ssd_restored,
                                finish_reason: "cancelled".into(),
                                ..Default::default()
                            });
                        }
                        prefilled = boundary;
                    }
                    pick.ssd_spilled |= match &mut self.v2 {
                        Some(v2) => {
                            v2.spill_live(&mut InklingLive::new(&mut self.engine, &mut self.dspark))
                        }
                        None => self
                            .prefix
                            .checkpoint_prefix(&self.engine, self.dspark.as_ref()),
                    };
                }
            }
        }
        let checkpoint = prompt_tokens.saturating_sub(1);
        let save_prompt = params.choice_count > 1
            || (!visual && params.retain_prompt && self.prefix.retains_prefixes());
        if params.choice_index == 0 && save_prompt && checkpoint > 0 {
            if checkpoint > prefilled {
                if !prefill_inkling_prefix(
                    &mut self.engine,
                    &mut self.dspark,
                    &prompt_ids[prefilled..checkpoint],
                    &vis_spans,
                    |n| on_event(StreamEvent::PrefillTokens(n)),
                )? {
                    return Ok(GenerateStats {
                        prompt_tokens,
                        cached_tokens: reuse,
                        ssd_spilled: pick.ssd_spilled,
                        ssd_restored: pick.ssd_restored,
                        finish_reason: "cancelled".into(),
                        ..Default::default()
                    });
                }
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

        let decode = |ids: &[u32]| self.tokenizer.decode(ids, false).ok();
        let tracer = match self.dspark {
            Some(_) => Tracer::new(&self.tap, decode),
            None => Tracer::plain(&self.tap, decode),
        };
        let on_event: &mut dyn FnMut(StreamEvent) -> bool = &mut |ev| {
            tracer.observe(&ev);
            on_event(ev)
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
            sampler.set_history(sampling.history(&prompt_ids));
            let result = if let Some(drafter) = self.dspark.as_mut() {
                let mut ttft_ms = None;
                generate_speculative_structured_stream(
                    &mut self.engine,
                    drafter,
                    active_prompt,
                    &prompt_ids,
                    active_visual,
                    max_new,
                    self.draft_steps,
                    &sampling,
                    &mut sampler,
                    &mut |event| {
                        on_event(StreamEvent::OutputTokens(1));
                        let event = match event {
                            StructuredEvent::Reasoning(text) if !text.is_empty() => {
                                StreamEvent::Reasoning(text)
                            }
                            StructuredEvent::Content(text) if !text.is_empty() => {
                                StreamEvent::Content(text)
                            }
                            _ => {
                                tracer.emitted(on_event);
                                return true;
                            }
                        };
                        ttft_ms.get_or_insert_with(|| t_request.elapsed().as_secs_f64() * 1000.0);
                        let connected = on_event(event);
                        tracer.emitted(on_event);
                        connected
                    },
                )
                .map(|generated| GenerateStats {
                    prompt_tokens,
                    cached_tokens: reuse,
                    ssd_spilled: pick.ssd_spilled,
                    ssd_restored: pick.ssd_restored,
                    completion_tokens: generated.completion_tokens,
                    finish_reason: if generated.stopped { "stop" } else { "length" }.into(),
                    stop_sequence: None,
                    ttft_ms,
                    decode_tok_s: Some(generated.decode_tok_s),
                    accept_rate_pct: (generated.examined > 0)
                        .then(|| 100.0 * generated.accepted as f64 / generated.examined as f64),
                    mean_k: (generated.steps > 0)
                        .then(|| generated.drafted as f64 / generated.steps as f64),
                    accepted_per_round: (generated.steps > 0)
                        .then(|| generated.accepted as f64 / generated.steps as f64),
                    prefix_cache_hit: Some(reuse > 0),
                    reasoning_tokens: None,
                    solospec: None,
                })
            } else {
                (|| {
                    let mut cancelled = false;
                    let prefill = self.engine.prefill_chunked(
                        active_prompt,
                        active_visual,
                        |_, _, _, count| {
                            if !on_event(StreamEvent::PrefillTokens(count)) {
                                cancelled = true;
                                return Err(String::from("request cancelled"));
                            }
                            Ok(())
                        },
                    );
                    if cancelled {
                        return Ok(GenerateStats {
                            prompt_tokens,
                            cached_tokens: reuse,
                            ssd_spilled: pick.ssd_spilled,
                            ssd_restored: pick.ssd_restored,
                            finish_reason: "cancelled".into(),
                            ..Default::default()
                        });
                    }
                    prefill?;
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
                        Some(&tracer),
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
            tracer.finish(on_event);
            if let Some(v2) = &mut self.v2 {
                if result.is_err() {
                    v2.forget_live();
                } else if !visual {
                    // The grammar state is not saved.
                    v2.finish_turn(None);
                }
            }
            if result.is_err() {
                self.engine.reset_caches()?;
            }
            return result;
        }

        let mut parser = InklingStreamParser::for_prompt(params.is_chat, &prompt_ids);
        let tokenizer = &self.tokenizer;
        let stops = &params.stop;
        let mut pending = crate::qwen35_cli::StopText::default();
        let mut matched_stop = None;
        let mut stopped_by_seq = false;
        let mut ttft_ms: Option<f64> = None;

        let mut handle_toks = |new_toks: &[u32]| -> bool {
            if new_toks.is_empty() {
                // A proposal is about to be verified.
                tracer.poll(on_event);
                return true;
            }
            on_event(StreamEvent::OutputTokens(new_toks.len()));
            if ttft_ms.is_none() && !new_toks.is_empty() {
                ttft_ms = Some(t_request.elapsed().as_secs_f64() * 1000.0);
            }
            for &tok in new_toks {
                for ev in parser.push_token(tok, tokenizer) {
                    let mapped = match ev {
                        ParsedDelta::Reasoning(r) => StreamEvent::Reasoning(r),
                        ParsedDelta::Content(c) => {
                            let (ready, stop) = pending.push(c, stops);
                            if let Some(delimiter) = stop {
                                matched_stop = Some(delimiter.to_owned());
                                stopped_by_seq = true;
                                if !ready.is_empty() && !on_event(StreamEvent::Content(ready)) {
                                    return false;
                                }
                                return false;
                            }
                            if ready.is_empty() {
                                continue;
                            }
                            StreamEvent::Content(ready)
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
                tracer.token(tok, parser.in_tool_call(), on_event);
                if stopped_by_seq {
                    return false;
                }
            }
            true
        };

        let mut sampler = None;
        let eos = self.engine.config().eos_token_id;
        let (completion_tokens, decode_tok_s, accept_rate_pct, mean_k, accepted_per_round, last_eos) =
            if let Some(dspark) = self.dspark.as_mut() {
                let gen = if sampling.is_greedy() {
                    generate_speculative_with_lookup_history(
                        &mut self.engine,
                        dspark,
                        active_prompt,
                        &prompt_ids,
                        active_visual,
                        max_new,
                        self.draft_steps,
                        &mut handle_toks,
                    )?
                } else {
                    generate_speculative_sampled_stream(
                        &mut self.engine,
                        dspark,
                        active_prompt,
                        &prompt_ids,
                        active_visual,
                        max_new,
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
                    gen.accepted_per_round(),
                    gen.token_ids.last() == Some(&eos),
                )
            } else {
                let gen = self.engine.generate_sampled_multimodal_stream(
                    active_prompt,
                    &prompt_ids,
                    active_visual,
                    max_new,
                    &sampling,
                    &mut handle_toks,
                )?;
                // A continued greedy reply runs its next token through the same decode graph. A
                // sampled one would prefill it, which may round differently.
                if sampling.is_greedy() {
                    sampler = muse_glimmer_cli::v2::reply_sampler(
                        &sampling, &sampling, &prompt_ids, &gen.token_ids, false, self.engine.pos(),
                    );
                }
                (
                    gen.token_ids.len(),
                    gen.decode_tok_s,
                    None,
                    None,
                    None,
                    gen.token_ids.last() == Some(&eos),
                )
            };

        if matched_stop.is_none() {
            let tail = std::mem::take(&mut pending.0);
            if !tail.is_empty() {
                let _ = on_event(StreamEvent::Content(tail));
            }
        }
        tracer.finish(on_event);
        if let Some(v2) = self.v2.as_mut().filter(|_| !visual) {
            v2.finish_turn(sampler);
        }
        let finish_reason = if parser.saw_tool_call {
            String::from("tool_calls")
        } else if stopped_by_seq || last_eos {
            String::from("stop")
        } else if completion_tokens >= max_new {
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
            stop_sequence: matched_stop,
            ttft_ms,
            decode_tok_s: Some(decode_tok_s),
            accept_rate_pct,
            mean_k,
            accepted_per_round,
            prefix_cache_hit: Some(reuse > 0),
            reasoning_tokens: None,
            solospec: None,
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
    /// Qwen3-MoE has no tool-call parser.
    fn supports_tools() -> bool {
        false
    }

    fn after_turn(&mut self) -> bool {
        self.q.after_turn()
    }

    fn save_checkpoint(
        &mut self,
        req: &SaveCheckpointRequest,
    ) -> Result<SaveCheckpointResponse, CheckpointError> {
        self.q.save_checkpoint(req)
    }

    fn restore_checkpoint(
        &mut self,
        req: &RestoreCheckpointRequest,
    ) -> Result<RestoreCheckpointResponse, CheckpointError> {
        self.q.restore_checkpoint(req)
    }

    fn list_checkpoints(&self) -> Result<Vec<CheckpointSummaryDto>, CheckpointError> {
        self.q.list_checkpoints()
    }

    fn verify_checkpoint(
        &self,
        sel: &CheckpointSelectorDto,
    ) -> Result<VerifyCheckpointResponse, CheckpointError> {
        self.q.verify_checkpoint(sel)
    }

    fn unpin_checkpoint(&mut self, sel: &CheckpointSelectorDto) -> Result<(), CheckpointError> {
        self.q.unpin_checkpoint(sel)
    }

    fn set_prefill_counter(&mut self, counter: Arc<AtomicU64>) {
        self.q.engine.set_prefill_counter(counter);
    }

    fn model_id(&self) -> &str {
        &self.model_id
    }

    fn vmm_stats(&self) -> Option<bare_server::VmmMetricsSnapshot> {
        let s = self.q.vmm_stats();
        Some(bare_server::VmmMetricsSnapshot {
            reserved_virtual_bytes: s.reserved_bytes as u64,
            committed_physical_bytes: s.committed_bytes as u64,
            peak_committed_bytes: s.peak_committed_bytes as u64,
            denied_total: self.q.engine.vmm_denied_total(),
        })
    }

    fn validate_response_format(format: &ResponseFormat) -> Result<(), String> {
        response_schema(format).map(|_| ())
    }

    fn count_tokens(&mut self, params: &GenerateParams) -> Result<usize, String> {
        qwen_cli::reject_qwen3_tools(params)?;
        qwen_cli::request_tokens(&self.q, params).map(|tokens| tokens.len())
    }

    fn generate_stream(
        &mut self,
        params: &GenerateParams,
        on_event: &mut dyn FnMut(StreamEvent) -> bool,
    ) -> Result<GenerateStats, String> {
        qwen_cli::reject_qwen3_tools(params)?;
        let t_request = Instant::now();
        let prompt = qwen_cli::request_tokens(&self.q, params)?;
        let (pick, prefilled) =
            qwen_cli::prepare_prefix(&mut self.prefix, &mut self.q, &prompt, params)?;
        let reuse = pick.reuse;
        if !on_event(StreamEvent::Start {
            prompt_tokens: prompt.len(),
            cached_tokens: reuse,
        }) {
            self.q.clear_v2_resume();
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
            sampler.set_history(sampling_params(params).history(&prompt));
            self.q.clear_v2_resume();
            let prefill = qwen_cli::prefill_qwen_chunks(
                &mut self.q.engine,
                &prompt[prefilled..],
                self.q.prefill_chunk,
                |n| on_event(StreamEvent::PrefillTokens(n)),
            );
            let result = match prefill {
                Ok(None) => {
                    self.q.abandon_turn()?;
                    return Ok(GenerateStats {
                        prompt_tokens: prompt.len(),
                        cached_tokens: reuse,
                        ssd_spilled: pick.ssd_spilled,
                        ssd_restored: pick.ssd_restored,
                        finish_reason: "cancelled".into(),
                        ..Default::default()
                    });
                }
                Ok(Some(_)) => decode_structured(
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
                    None, // the server shows its text
                    on_event,
                ),
                Err(e) => Err(e),
            };
            let mut stats = match result {
                Ok(stats) => stats,
                Err(e) => {
                    self.q.abandon_turn()?;
                    return Err(e);
                }
            };
            self.q.mark_v2_structured_turn();
            stats.cached_tokens = reuse;
            stats.ssd_spilled = pick.ssd_spilled;
            stats.ssd_restored = pick.ssd_restored;
            stats.prefix_cache_hit = Some(reuse > 0);
            return Ok(stats);
        }

        let sampling = sampling_params(params);
        let mut utf8_tokens = Vec::new();
        let mut read = 0;
        let mut prefix = 0;
        let mut ttft_ms = None;
        let mut pending = crate::qwen35_cli::StopText::default();
        let mut matched_stop = None;
        let mut content_started = false;
        let mut stopped = false;
        let Some(first) = qwen_cli::prefill_qwen_chunks(
            &mut self.q.engine,
            &prompt[prefilled..],
            self.q.prefill_chunk,
            |n| on_event(StreamEvent::PrefillTokens(n)),
        )?
        else {
            self.q.clear_v2_resume();
            return Ok(GenerateStats {
                prompt_tokens: prompt.len(),
                cached_tokens: reuse,
                ssd_spilled: pick.ssd_spilled,
                ssd_restored: pick.ssd_restored,
                finish_reason: "cancelled".into(),
                ..Default::default()
            });
        };
        let generated = self.q.generate_cached_stream(
            &prompt,
            prefilled,
            &sampling,
            params.max_tokens,
            &mut |tokens, tokenizer| {
                if !on_event(StreamEvent::OutputTokens(tokens.len())) {
                    return false;
                }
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
                    let (ready, stop) = pending.push(delta.to_string(), &params.stop);
                    if let Some(delimiter) = stop {
                        matched_stop = Some(delimiter.to_owned());
                        stopped = true;
                        if !ready.is_empty() {
                            on_event(StreamEvent::Content(ready));
                        }
                        return false;
                    }
                    if !ready.is_empty() && !on_event(StreamEvent::Content(ready)) {
                        return false;
                    }
                }
                true
            },
            first,
        )?;
        if matched_stop.is_none() {
            let tail = std::mem::take(&mut pending.0);
            if !tail.is_empty() {
                on_event(StreamEvent::Content(tail));
            }
        }
        let completion_tokens = generated.token_ids.len();
        let eos = generated
            .token_ids
            .last()
            .is_some_and(|tok| self.stop_ids.contains(tok));
        let finish = if eos || stopped {
            "stop"
        } else if completion_tokens >= params.max_tokens {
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
            stop_sequence: matched_stop,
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
    if config.on_listening.is_none() {
        println!(
            "bare serve listening on http://{bind} (qwen3_moe, loaded in {:.1} ms, max_seq_len={}, prefix_slots={total}, auth={})",
            q.load_ms, q.engine.max_seq_len, config.api_key.is_some()
        );
    }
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
    fp8_trunk: bool,
    nemochonk: nemochonk_cli::NemoChonkFlags,
    exec_mode: ExecMode,
    draft_temp_scale: Option<f32>,
    draft_steps: usize,
    use_spec: bool,
    drafter_choice: DrafterChoice,
    no_mtp: bool,
    mem_cfg: MemoryGuardConfig,
    shortlist_len: Option<usize>,
    no_shortlist: bool,
    lora_flags: qwen4_cli::LoraFlags,
    /// Collected here; `run_serve` and `run_chat` apply them.
    vmm: vmm_cli::VmmFlags,
    /// Muse Glimmer flags that have no effect on other architectures.
    muse: muse_glimmer_cli::MuseOptions,
}

impl Default for EngineOptions {
    fn default() -> Self {
        Self {
            max_seq_len: None,
            ssd_dir: None,
            ssd_bytes: None,
            exact_prefill: false,
            fp8_dense: false,
            fp8_trunk: false,
            nemochonk: nemochonk_cli::NemoChonkFlags::default(),
            exec_mode: ExecMode::Exact,
            draft_temp_scale: None,
            draft_steps: DRAFT_STEPS_AUTO,
            use_spec: false,
            drafter_choice: DrafterChoice::Auto,
            no_mtp: false,
            mem_cfg: MemoryGuardConfig::default(),
            shortlist_len: None,
            no_shortlist: false,
            lora_flags: qwen4_cli::LoraFlags::default(),
            vmm: vmm_cli::VmmFlags::default(),
            muse: muse_glimmer_cli::MuseOptions::default(),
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
        if self.vmm.parse_flag(&args[*i]) {
            return Ok(true);
        }
        if self.muse.parse_flag(args, i)? || self.nemochonk.parse_flag(args, i)? {
            return Ok(true);
        }
        match args[*i].as_str() {
            "--max-seq-len" => {
                self.max_seq_len = Some(parse_context_tokens(args, i)?)
            }
            "--draft-steps" => self.draft_steps = parse_draft_steps_flag(args, i)?,
            "--draft-temp-scale" => {
                self.draft_temp_scale = Some(parse_draft_temp_scale_flag(args, i)?);
            }
            "--exact-prefill" => self.exact_prefill = true,
            "--fp8-dense" => self.fp8_dense = true,
            "--fp8-trunk" => self.fp8_trunk = true,
            "--mode" => self.exec_mode = parse_mode_flag(args, i)?,
            "--drafter" => {
                // `--no-mtp` only stood in for a drafter until one was named.
                if self.no_mtp && self.drafter_choice == DrafterChoice::Dflash2(Some("none".into())) {
                    self.drafter_choice = DrafterChoice::Auto;
                }
                parse_drafter_flag(args, i, &mut self.drafter_choice)?;
                self.use_spec = true;
            }
            "--no-mtp" => {
                self.no_mtp = true;
                // `bare chat` reads `drafter_choice` through `nemochonk_mtp`.
                if self.drafter_choice == DrafterChoice::Auto {
                    self.drafter_choice = DrafterChoice::Dflash2(Some("none".into()));
                }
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

    fn nemochonk_modes(&self) -> Result<nemochonk_cli::NemoChonkModes, String> {
        nemochonk_modes(
            self.exec_mode, &self.nemochonk, &self.drafter_choice, self.no_mtp, self.fp8_trunk,
            self.muse.use_codrafter, self.draft_steps,
        )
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
    use bare_model::startup::{self, Event, Step};
    let (ssd, v2_ssd) = inkling_ssd_configs(
        ssd,
        SsdCacheConfig::from_env(),
        options.use_spec,
        &options.drafter_choice,
    );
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

    use bare_model::weights::ExpertWeights;
    let nvfp4 = text_weights.layers.iter().any(|l| matches!(l.experts, ExpertWeights::Nvfp4 { .. }));
    let mxfp8 = text_weights.layers.iter().any(|l| matches!(l.experts, ExpertWeights::Mxfp8 { .. }));
    startup::report(Event::Experts(match (nvfp4, mxfp8) {
        (true, true) => "NVFP4/MXFP8",
        (false, true) => "MXFP8",
        _ => "NVFP4",
    }));
    startup::report(Event::Context(eff_max_seq_len));
    startup::step(Step::Weights);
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
    if !lora_cfg.specs.is_empty() {
        startup::step(Step::Adapters);
    }
    let _ = engine.load_lora_adapters(&lora_cfg.specs, lora_cfg.merge)?;
    if options.fp8_dense {
        engine.enable_fp8_dense(&guard)?;
    }

    engine.set_exact_prefill(options.exact_prefill);

    let mut dspark = if options.use_spec {
        startup::step(match options.drafter_choice {
            DrafterChoice::SoloSpec(_) => return Err("SoloSpec requires qwen3_5".into()),
            DrafterChoice::Auto | DrafterChoice::Dspark => Step::Dspark,
            DrafterChoice::Dflash2(_) => Step::Dflash,
        });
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
        startup::step(Step::Graphs);
        bare_model::prewarm_speculative_graphs(&mut engine, drafter, options.draft_steps)?;
    }

    startup::step(Step::Cache);
    let prefix = if v2_ssd.is_some() {
        PrefixCache::new_ram_only(prefix_slots, &engine, dspark.as_ref(), &guard)?
    } else {
        PrefixCache::new_with_ssd_config(prefix_slots, &engine, dspark.as_ref(), &guard, ssd)?
    };
    let v2 = match v2_ssd {
        Some(ssd) => {
            let identity = || {
                inkling_identity(
                    &dir,
                    options.exec_mode,
                    options.exact_prefill,
                    options.fp8_dense,
                    engine.inkling_kernels().native_moe_prefill(),
                    dspark.is_some(),
                    engine.active_lora_fingerprint(),
                )
            };
            qwen_cli::Checkpoints::open("inkling2", Some(ssd), identity, engine.max_seq_len())?
        }
        None => None,
    };
    let mut backend = BareBackend {
        vision: None,
        dspark,
        engine,
        tokenizer: Arc::new(tokenizer),
        model_id: String::from("thinkingmachines/Inkling-2-Mini"),
        model_dir: dir,
        guard,
        draft_steps: options.draft_steps,
        prefix,
        v2,
        structured_vocab: std::sync::OnceLock::new(),
        lora: lora_cfg.clone(),
        tap: Tap::default(),
    };
    if !lora_cfg.specs.is_empty() {
        let fp = activate_inkling_lora(
            &mut backend.engine,
            &lora_cfg,
            lora_cfg.default_name(),
            |fp, tag| backend.prefix.set_active_adapter(fp, tag),
        )?;
        if let Some(v2) = &mut backend.v2 {
            v2.switch_adapter(fp);
        }
        let message = || format!(
            "Inkling LoRA loaded: {} adapters (initial {})",
            lora_cfg.infos.len(),
            qwen4_cli::adapter_hex(&fp)
        );
        startup::diagnostic(message, |_| message());
    }
    Ok((backend, prefix_slots))
}

/// Applies the VMM flags before `chat_cli` parses its options and loads an engine.
/// `chat_cli` accepts them through `EngineOptions` and rejects them in HTTP mode.
fn run_chat(args: &[String]) -> Result<(), String> {
    let mut vmm = vmm_cli::VmmFlags::default();
    for arg in args {
        vmm.parse_flag(arg);
    }
    vmm.apply()?;
    if args.iter().any(|arg| arg == "-h" || arg == "--help") {
        // Parse so `--draft-temp-scale` is validated even on the help path.
        let _ = draft_temp_scale_from_args(args)?;
        chat_cli::run(args)?;
        println!("\n{NEMOCHONK_HELP}");
        return Ok(());
    }
    apply_draft_temp_scale(draft_temp_scale_from_args(args)?);
    match nemochonk_chat(args)? {
        Some((args, modes)) => {
            nemochonk_cli::set_chat_modes(modes)?;
            chat_cli::run(&args)
        }
        None => chat_cli::run(args),
    }
}

/// `chat_cli` knows no NemoChonk drafter but MTP. For a NemoChonk directory, take the drafter and
/// precision flags out of `args` and return the modes they select, or `None` for other models.
fn nemochonk_chat(
    args: &[String],
) -> Result<Option<(Vec<String>, nemochonk_cli::NemoChonkModes)>, String> {
    let mut engine = EngineOptions::default();
    let mut rest = Vec::new();
    let mut nemochonk = false;
    let mut i = 0;
    while i < args.len() {
        let start = i;
        let flag = args[i].as_str();
        let taken = match flag {
            // Their values may look like flags or models.
            "--system" | "--url" | "--api-key" | "--model" | "--theme" | "--reasoning-effort"
            | "--temperature" | "--top-p" | "--max-tokens" => {
                i = (i + 1).min(args.len() - 1);
                false
            }
            _ if engine.parse_flag(args, &mut i)? => matches!(
                flag,
                "--codrafter" | "--drafter" | "--drafter-dir" | "--draft-steps" | "--no-mtp"
                | "--fp8-gdp" | "--fp8-lm-head" | "--no-fp8-lm-head"
            ),
            _ => {
                let dir = Path::new(flag);
                nemochonk |= dir.is_dir()
                    && ModelKind::detect(dir).is_ok_and(|kind| kind == ModelKind::NemoChonk);
                false
            }
        };
        if !taken {
            rest.extend_from_slice(&args[start..=i]);
        }
        i += 1;
    }
    // HTTP mode loads no model, and `chat_cli` rejects the flags itself.
    if args.iter().any(|arg| arg == "--url") {
        return Ok(None);
    }
    if !nemochonk {
        engine
            .nemochonk
            .check_model(false)
            .map_err(|e| format!("{e}, given as a local directory"))?;
        return Ok(None);
    }
    let modes = engine.nemochonk_modes()?;
    let drafter = if modes.use_mtp { "mtp" } else { "none" };
    rest.extend(["--drafter".to_owned(), drafter.to_owned()]);
    Ok(Some((rest, modes)))
}

fn run_serve(args: &[String]) -> Result<(), String> {
    let mut verbose = false;
    let mut no_color = false;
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
    let mut requested_lanes: Option<usize> = None;

    let mut engine_options = EngineOptions::default();
    let mut mtp = 0;
    let mut cli_sampling = SamplingDefaults::default();
    let mut qwen35_flags = qwen35_cli::TargetOnlyFlags::default();
    let mut i = 0;
    while i < args.len() {
        qwen35_flags.observe(&args[i]);
        if engine_options.parse_flag(args, &mut i)? {
            i += 1;
            continue;
        }
        if let Some(slot) = sampling_default_slot(&args[i]) {
            let flag = SAMPLING_DEFAULT_FLAGS[slot].0;
            let raw = parse_str_flag(args, &mut i, flag)?;
            set_sampling_default(&mut cli_sampling, slot, &raw, &format!("{flag} {raw}"))?;
            i += 1;
            continue;
        }
        match args[i].as_str() {
            "--verbose" => verbose = true,
            "--no-color" => no_color = true,
            "--host" => host = parse_str_flag(args, &mut i, "--host")?,
            "--mtp" | "-mtp" => mtp = parse_mtp_flag(args, &mut i)?,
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
            "--max-queue" => {
                serve_config.max_queue = parse_nonzero_usize_flag(args, &mut i, "--max-queue")?.get();
            }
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
                let lanes = parse_u64_flag(args, &mut i, "--batch-lanes")? as usize;
                let max = bare_model::qwen4_batch::MAX_QWEN4_LANES;
                if !(1..=max).contains(&lanes) {
                    return Err(format!("--batch-lanes must be 1..={max}, got {lanes}"));
                }
                requested_lanes = Some(lanes);
            }
            "-h" | "--help" => {
                println!("{SERVE_HELP}\n\n{NEMOCHONK_HELP}");
                return Ok(());
            }
            other if !other.starts_with('-') && model_dir.is_none() => {
                model_dir = Some(PathBuf::from(other));
            }
            other => return Err(format!("unexpected argument for `bare serve`: {other}")),
        }
        i += 1;
    }

    engine_options.vmm.apply()?;
    apply_draft_temp_scale(engine_options.draft_temp_scale);
    // Fail fast on invalid sampling defaults, before any model resolution or GPU load.
    serve_config.sampling_defaults = resolve_sampling_defaults(cli_sampling, |var| env::var(var).ok())?;
    engine_options.muse.prefix_slots = prefix_slots;
    let port = u16::try_from(port).map_err(|_| format!("--port must be 0..=65535, got {port}"))?;
    let bind_addr = bare_server::bind_address(&host, port);
    let warning = bare_server::network_auth_warning(&host, port, &serve_config);
    let preview = env::var("BARE_SERVE_UI_PREVIEW").as_deref() == Ok("1");
    if preview && model_dir.is_none() {
        model_dir = Some("Qwen4-35B-A3B".into());
    }

    serve_config.execution = Some(engine_options.exec_mode.execution_label(engine_options.fp8_dense));
    let ssd = engine_options.ssd_config()?;
    let model_spec =
        model_dir.ok_or_else(|| String::from("usage: bare serve <model_dir_or_hf_repo> ..."))?;
    let ui = serve_cli::Display::start(
        // The default depends on the model. Its plan below replaces this.
        &model_spec, &bind_addr, &engine_options, requested_lanes.unwrap_or(1), &mut serve_config,
        no_color, verbose, warning, preview,
    )?;
    if preview {
        return ui.preview();
    }
    let (dir, kind) = resolve_decode_model(
        &model_spec,
        &engine_options.drafter_choice,
        engine_options.use_spec,
        mtp,
    )?;
    let batch_lanes = resolve_serve_batch_lanes(kind, requested_lanes);
    check_model_flags(
        kind,
        engine_options.draft_steps,
        engine_options.muse.adapter.as_deref(),
    )?;
    check_qwen4_shortlist(kind, engine_options.shortlist_len, engine_options.no_shortlist)?;
    engine_options.muse.codrafter.check_model(kind)?;
    check_codrafter(engine_options.muse.use_codrafter, kind)?;
    engine_options.nemochonk.check_model(kind == ModelKind::NemoChonk)?;
    muse_glimmer_cli::check_verify_width(engine_options.muse.verify_width, kind)?;
    if engine_options.fp8_trunk && kind != ModelKind::NemoChonk {
        return Err("--fp8-trunk requires NemoChonk".into());
    }
    let qwen4 = is_qwen4_dir(&dir);
    if !qwen4 {
        if batch_lanes > MAX_LANES {
            return Err(format!("--batch-lanes above {MAX_LANES} requires Qwen4"));
        }
        let dense = if engine_options.fp8_dense { "fp8" } else { "bf16" };
        serve_config.execution = Some(format!(
            "mode={}; dense={dense}; reordered-ops=none", engine_options.exec_mode
        ));
    }
    if prefix_cache_ram_percent.is_some() && (!qwen4 || batch_lanes == 1) {
        return Err("--prefix-cache-ram-percent requires Qwen4 multi-lane serving (--batch-lanes 2..=16)".into());
    }
    if kind == ModelKind::MuseGlimmer {
        muse_glimmer_cli::check_flags(args, engine_options.use_spec)?;
        ui.muse(matches!(engine_options.drafter_choice, DrafterChoice::Dflash2(_)), batch_lanes);
        let model_id = model_spec.to_string_lossy().trim_end_matches('/').to_owned();
        if batch_lanes > 1 {
            let backend = muse_glimmer_cli::MultiLaneBackend::load(
                &dir, model_id, &engine_options, batch_lanes,
            )?;
            serve_config.execution = Some(backend.execution_label());
            if serve_config.on_listening.is_none() {
                println!("bare serve listening on http://{bind_addr} (muse_glimmer multi-lane, batch_lanes={batch_lanes}, max_seq_len={})", backend.capacity());
            }
            return serve_http_with_config(&bind_addr, backend, serve_config);
        }
        let backend = muse_glimmer_cli::Backend::for_chat(&dir, model_id, &engine_options)?;
        serve_config.execution = Some(backend.execution_label());
        if serve_config.on_listening.is_none() {
            println!("bare serve listening on http://{bind_addr} (muse_glimmer, max_seq_len={})", backend.capacity());
        }
        return serve_http_with_config(&bind_addr, backend, serve_config);
    }
    if qwen4 {
        let cfg = Qwen4Config::from_dir(&dir)?;
        if cfg.native_fp8_projections > 0 {
            let dense = cfg.dense_label(engine_options.fp8_dense);
            serve_config.execution =
                Some(engine_options.exec_mode.execution_label_with_dense(dense));
            bare_model::startup::report(bare_model::startup::Event::Dense(dense));
        }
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
        opts.exec_mode = engine_options.exec_mode;
        opts.shortlist_len = engine_options.shortlist_for_qwen4();
        opts.no_shortlist = engine_options.no_shortlist;
        opts.ssd_cache = ssd.clone();
        opts.lora_flags = engine_options.lora_flags.clone();
        let model_id = model_spec
            .to_string_lossy()
            .trim_end_matches('/')
            .to_string();
        ui.qwen4(&dir, &opts);
        if batch_lanes > 1 {
            if let Some(multi) = qwen4_cli::Qwen4MultiLaneServeBackend::load_http_multilane(
                &dir,
                model_id.clone(),
                &opts,
                prefix_cache_ram_percent.unwrap_or(qwen4_cli::DEFAULT_PREFIX_CACHE_RAM_PERCENT),
            )? {
                if serve_config.on_listening.is_none() {
                    println!(
                        "bare serve listening on http://{bind_addr} (qwen4_moe multi-lane, batch_lanes={batch_lanes}, spec={}, shortlist={}, auth={})",
                        engine_options.use_spec,
                        if opts.no_shortlist { "off" } else { "on" },
                        serve_config.api_key.is_some()
                    );
                }
                return serve_http_with_config(&bind_addr, multi, serve_config);
            }
            if prefix_cache_ram_percent.is_some() {
                return Err("--prefix-cache-ram-percent requires the Qwen4 paged multi-lane backend".into());
            }
        }
        let (backend, max_seq_len) = qwen4_cli::load_http_serve_backend(&dir, model_id, &opts)?;
        if serve_config.on_listening.is_none() {
            println!(
                "bare serve listening on http://{bind_addr} (qwen4_moe, max_seq_len={max_seq_len}, spec={}, shortlist={}, auth={})",
                engine_options.use_spec,
                if opts.no_shortlist { "off" } else { "on" },
                serve_config.api_key.is_some()
            );
        }
        return serve_http_with_config(&bind_addr, backend, serve_config);
    }
    if kind == ModelKind::Qwen35 {
        qwen35_flags.check_serving()?;
        let accelerator =
            qwen_accelerator(&engine_options.drafter_choice, engine_options.use_spec, mtp)?;
        if batch_lanes != 1 {
            return Err("qwen3_5 supports one live sequence".into());
        }
        ui.qwen35(&accelerator);
        return qwen35_cli::serve(
            &dir,
            engine_options,
            &bind_addr,
            model_spec.to_string_lossy().into_owned(),
            serve_config,
            &accelerator,
            prefix_slots,
        );
    }
    if kind == ModelKind::Qwen3Moe {
        ui.single_lane(false);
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
    if kind == ModelKind::NemoChonk {
        if batch_lanes > bare_model::nemochonk_batch::MAX_LANES {
            return Err(format!(
                "NemoChonk supports --batch-lanes 1..={}, got {batch_lanes}",
                bare_model::nemochonk_batch::MAX_LANES
            ));
        }
        if engine_options.fp8_dense {
            return Err("--fp8-dense does not apply to NemoChonk; use --fp8-trunk".into());
        }
        let modes = engine_options.nemochonk_modes()?;
        ui.muse(modes.dflash2_dir.is_some(), batch_lanes);
        serve_config.execution = Some(modes.execution_label());
        let opts = nemochonk_opts(
            engine_options.max_seq_len,
            &engine_options.mem_cfg,
            modes,
            prefix_slots,
            ssd,
            bare_model::NemoChonkReasoningEffort::High,
            None,
            None,
            0,
            1,
            engine_options.shortlist_len,
            engine_options.no_shortlist,
        );
        let model_id = model_spec
            .to_string_lossy()
            .trim_end_matches('/')
            .to_string();
        if batch_lanes > 1 {
            return nemochonk_cli::serve_nemochonk_multilane(
                &dir,
                model_id,
                &opts,
                batch_lanes,
                &bind_addr,
                serve_config,
            );
        }
        return nemochonk_cli::serve_nemochonk(&dir, model_id, &opts, &bind_addr, serve_config);
    }
    if engine_options.fp8_trunk {
        return Err("--fp8-trunk requires NemoChonk".into());
    }
    ui.inkling(&engine_options, batch_lanes);
    let t_load = Instant::now();

    let (backend, prefix_slots) =
        load_inkling_backend(dir, &engine_options, prefix_slots, batch_lanes, ssd)?;
    let use_spec = engine_options.use_spec;
    let draft_steps = engine_options.draft_steps;
    let eff_max_seq_len = backend.engine.max_seq_len();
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
    if serve_config.on_listening.is_none() {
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

/// `bare serve` sampling-default flags and their environment fallbacks, in
/// `SamplingDefaults` field order.
const SAMPLING_DEFAULT_FLAGS: [(&str, &str); 6] = [
    ("--default-temperature", "BARE_DEFAULT_TEMPERATURE"),
    ("--default-top-p", "BARE_DEFAULT_TOP_P"),
    ("--default-top-k", "BARE_DEFAULT_TOP_K"),
    ("--default-min-p", "BARE_DEFAULT_MIN_P"),
    ("--default-presence-penalty", "BARE_DEFAULT_PRESENCE_PENALTY"),
    ("--default-repetition-penalty", "BARE_DEFAULT_REPETITION_PENALTY"),
];

fn sampling_default_slot(flag: &str) -> Option<usize> {
    SAMPLING_DEFAULT_FLAGS.iter().position(|(name, _)| *name == flag)
}

fn sampling_default_is_set(defaults: &SamplingDefaults, slot: usize) -> bool {
    match slot {
        0 => defaults.temperature.is_some(),
        1 => defaults.top_p.is_some(),
        2 => defaults.top_k.is_some(),
        3 => defaults.min_p.is_some(),
        4 => defaults.presence_penalty.is_some(),
        _ => defaults.repetition_penalty.is_some(),
    }
}

/// Parses and range-checks one sampling default from `source` (a flag or env var)
/// into `defaults`. `top_k` takes a non-negative integer or `-1` (disabled, as `0`).
fn set_sampling_default(
    defaults: &mut SamplingDefaults,
    slot: usize,
    raw: &str,
    source: &str,
) -> Result<(), String> {
    let raw = raw.trim();
    let float = || {
        raw.parse::<f32>()
            .map_err(|_| format!("invalid {source}: expected a number, got {raw:?}"))
    };
    let mut one = SamplingDefaults::default();
    match slot {
        0 => one.temperature = Some(float()?),
        1 => one.top_p = Some(float()?),
        2 => {
            one.top_k = Some(match raw.parse::<i64>() {
                Ok(-1) => Some(0),
                Ok(k) => usize::try_from(k).ok(),
                Err(_) => None,
            }
            .ok_or_else(|| {
                format!("invalid {source}: expected a non-negative integer or -1, got {raw:?}")
            })?)
        }
        3 => one.min_p = Some(float()?),
        4 => one.presence_penalty = Some(float()?),
        _ => one.repetition_penalty = Some(float()?),
    }
    one.validate().map_err(|e| format!("invalid {source}: {e}"))?;
    defaults.temperature = one.temperature.or(defaults.temperature);
    defaults.top_p = one.top_p.or(defaults.top_p);
    defaults.top_k = one.top_k.or(defaults.top_k);
    defaults.min_p = one.min_p.or(defaults.min_p);
    defaults.presence_penalty = one.presence_penalty.or(defaults.presence_penalty);
    defaults.repetition_penalty = one.repetition_penalty.or(defaults.repetition_penalty);
    Ok(())
}

/// CLI `--default-*` values, else non-empty `BARE_DEFAULT_*` env vars, else unset.
/// An env var is only read (and validated) when its flag was not given.
fn resolve_sampling_defaults(
    cli: SamplingDefaults,
    env: impl Fn(&str) -> Option<String>,
) -> Result<SamplingDefaults, String> {
    let mut defaults = cli;
    for (slot, (_, var)) in SAMPLING_DEFAULT_FLAGS.iter().enumerate() {
        if sampling_default_is_set(&cli, slot) {
            continue;
        }
        if let Some(raw) = env(var).filter(|s| !s.trim().is_empty()) {
            set_sampling_default(&mut defaults, slot, &raw, &format!("{var}={raw}"))?;
        }
    }
    defaults.validate()?;
    Ok(defaults)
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
    let action = match args.first().map(String::as_str) {
        Some("status") => "status",
        Some("clear") => "clear",
        Some("prune") => "prune",
        Some("checkpoints") => "checkpoints",
        Some("verify") => "verify",
        Some("unpin") => "unpin",
        Some("gc") => "gc",
        Some("prune-legacy") => "prune-legacy",
        Some("--help" | "-h") => {
            writeln!(out, "{CACHE_HELP}").map_err(|e| e.to_string())?;
            return Ok(());
        }
        Some(other) => {
            return Err(format!(
                "unknown cache action {other}; use status, clear or prune, \
                 or checkpoints, verify, unpin, gc, prune-legacy (see bare cache --help)"
            ))
        }
        None => {
            return Err(
                "bare cache needs an action: status, clear or prune, \
                 or checkpoints, verify, unpin, gc, prune-legacy (see bare cache --help)"
                    .into(),
            )
        }
    };
    let is_v2_action = matches!(
        action,
        "checkpoints" | "verify" | "unpin" | "gc" | "prune-legacy"
    );
    let mut dir: Option<PathBuf> = None;
    let mut keep: Option<String> = None;
    let mut v2_args: Vec<String> = Vec::new();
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
            other if is_v2_action && !other.starts_with("--") => {
                v2_args.push(other.to_owned());
            }
            other => return Err(format!("unexpected argument for `bare cache {action}`: {other}")),
        }
        i += 1;
    }
    let dir = dir
        .or_else(ssd_dir_from_env)
        .ok_or("set BARE_SSD_CACHE_DIR or supply --dir")?;

    if is_v2_action {
        return cache_v2_cli::run_v2_cache_command(action, &v2_args, &dir, out);
    }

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
        if cache_v2_cli::has_v2_files(&dir) {
            cache_v2_cli::write_v2_status_section(&dir, out)?;
        }
    }
    Ok(())
}

const THEME_HELP: &str = "\
USAGE
    bare theme            Show the active theme and where it comes from
    bare theme dark       Save dark (the default) for future runs
    bare theme light      Save light for future runs

The saved theme lives in ~/.config/bare/settings (or $XDG_CONFIG_HOME/bare/settings).
--theme <dark|light> on chat, monitor, xray, bench or serve, or BARE_THEME, overrides it for one run.
In bare chat use /theme; in bare monitor and bare xray press t.";

fn run_theme(args: &[String], out: &mut impl std::io::Write) -> Result<(), String> {
    use theme::{Row, Source, ThemeName, ACCENT, MUTED, STRONG};
    let color = std::io::IsTerminal::is_terminal(&std::io::stdout()) && env::var_os("NO_COLOR").is_none();
    let write = |out: &mut dyn std::io::Write, theme: ThemeName, row: Row| -> Result<(), String> {
        let ink = theme::Ink::new(theme, color);
        writeln!(out, "{}{}", row.render(&ink), ink.reset()).map_err(|e| e.to_string())
    };
    match args {
        [] => {
            let (active, source) = theme::resolve(None);
            let path = theme::settings_path().map(|p| theme::tilde(&p)).unwrap_or_default();
            let from = match source {
                Source::Flag => "from --theme".to_owned(),
                Source::Env => "from BARE_THEME".to_owned(),
                Source::Saved => format!("saved in {path}"),
                Source::Default => "default · bare theme light to change".to_owned(),
            };
            write(out, active, Row::new().text("● ", ACCENT).text(format!("Theme {}", active.as_str()), STRONG).text(format!("  {from}"), MUTED))
        }
        [flag] if flag == "-h" || flag == "--help" => {
            writeln!(out, "{THEME_HELP}").map_err(|e| e.to_string())
        }
        [name] => {
            let chosen = ThemeName::parse(name)
                .ok_or_else(|| format!("unknown theme {name}; use dark or light"))?;
            let path = theme::save(chosen)?;
            write(out, chosen, Row::new().text("● ", ACCENT).text(format!("Theme {}", chosen.as_str()), STRONG).text(format!("  saved to {}", theme::tilde(&path)), MUTED))?;
            if let Some(other) = env::var("BARE_THEME").ok().as_deref().and_then(ThemeName::parse) {
                if other != chosen {
                    write(out, chosen, Row::new().text(format!("  BARE_THEME={} still overrides it in this shell", other.as_str()), MUTED))?;
                }
            }
            Ok(())
        }
        _ => Err("usage: bare theme [dark|light]".into()),
    }
}

fn main() -> ExitCode {
    let mut args: Vec<String> = env::args().skip(1).collect();
    if args.is_empty() {
        print_help();
        return ExitCode::SUCCESS;
    }
    if matches!(args[0].as_str(), "chat" | "monitor" | "xray" | "bench" | "serve" | "service") {
        match theme::take_theme_flag(&mut args) {
            Ok(flag) => theme::set_active(theme::resolve(flag).0),
            Err(e) => {
                eprintln!("error: {e}");
                return ExitCode::FAILURE;
            }
        }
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
            match run_chat(&args[1..]) {
                Ok(()) => ExitCode::SUCCESS,
                Err(e) => {
                    eprintln!("error: {e}");
                    ExitCode::FAILURE
                }
            }
        }
        "theme" => match run_theme(&args[1..], &mut std::io::stdout().lock()) {
            Ok(()) => ExitCode::SUCCESS,
            Err(e) => {
                eprintln!("error: {e}");
                ExitCode::FAILURE
            }
        },
        "service" => match service_cli::run(&args[1..]) {
            Ok(()) => ExitCode::SUCCESS,
            Err(e) => {
                eprintln!("error: {e}");
                ExitCode::FAILURE
            }
        },
        "monitor" => match monitor_cli::run(&args[1..]) {
            Ok(()) => ExitCode::SUCCESS,
            Err(e) => {
                eprintln!("error: {e}");
                ExitCode::FAILURE
            }
        },
        "xray" => match xray_cli::run(&args[1..]) {
            Ok(()) => ExitCode::SUCCESS,
            Err(e) => {
                eprintln!("error: {e}");
                ExitCode::FAILURE
            }
        },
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

    #[test]
    fn cache_command_dispatches_v2_actions_and_status() {
        use bare_model::prefix_cache::ssd_cache::index::PinIndex;
        let dir = std::env::temp_dir().join(format!("bare-cli-v2-dispatch-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let d = dir.to_string_lossy().into_owned();

        // Empty / v1-only directory omits the v2 status section.
        let mut out = Vec::new();
        cache_command(&["status".into(), "--dir".into(), d.clone()], &mut out).unwrap();
        let text = String::from_utf8(out).unwrap();
        assert!(!text.contains("v2 store:"), "{text}");

        // Initialize a header-only v2 store and place a legacy .bssd file.
        drop(PinIndex::open_and_recover(&dir, |_, _, _| Ok(Vec::new())).unwrap());
        fs::write(dir.join("legacy.bssd"), b"abcd").unwrap();

        let mut out = Vec::new();
        cache_command(&["status".into(), "--dir".into(), d.clone()], &mut out).unwrap();
        let text = String::from_utf8(out).unwrap();
        assert!(text.contains("v2 store:"), "{text}");
        assert!(text.contains("v2 pins.log: present and valid"), "{text}");

        let mut out = Vec::new();
        cache_command(&["checkpoints".into(), "--dir".into(), d.clone()], &mut out).unwrap();
        assert_eq!(String::from_utf8(out).unwrap(), "No v2 checkpoints found\n");

        let mut out = Vec::new();
        cache_command(&["gc".into(), "--dir".into(), d.clone()], &mut out).unwrap();
        assert_eq!(
            String::from_utf8(out).unwrap(),
            "gc removed 0 segments, freed 0 bytes\n"
        );

        let mut out = Vec::new();
        cache_command(&["prune-legacy".into(), "--dir".into(), d.clone()], &mut out).unwrap();
        assert!(
            String::from_utf8(out).unwrap().starts_with("pruned 1 legacy .bssd files, freed 4 bytes")
        );

        let err = cache_command(
            &["verify".into(), "--dir".into(), d.clone(), "--bogus".into()],
            &mut Vec::new(),
        )
        .unwrap_err();
        assert!(err.contains("unexpected argument"), "{err}");

        let err = cache_command(
            &["verify".into(), "id:1".into(), "--dir".into(), d.clone()],
            &mut Vec::new(),
        )
        .unwrap_err();
        assert!(!err.contains("unexpected argument"), "{err}");

        let err = cache_command(
            &["unpin".into(), "missing-tag".into(), "--dir".into(), d],
            &mut Vec::new(),
        )
        .unwrap_err();
        assert!(err.contains("no checkpoint is bound to tag 'missing-tag'"), "{err}");

        let _ = fs::remove_dir_all(&dir);
    }
}

#[cfg(test)]
mod main_wiring_tests {
    use super::*;
    use bare_model::inkling2_v2::Inkling2V2Layout;

    #[test]
    fn inkling_ssd_directory_has_one_format() {
        let flag = Some(SsdCacheConfig::new("/flag", 1));
        let env = Some(SsdCacheConfig::new("/env", 2));
        let dir = |c: &Option<SsdCacheConfig>| c.as_ref().map(|c| c.dir.display().to_string());
        for (use_spec, drafter) in [
            (false, DrafterChoice::Auto),
            (false, DrafterChoice::Dflash2(None)),
            (true, DrafterChoice::Auto),
            (true, DrafterChoice::Dspark),
        ] {
            let (v1, v2) = inkling_ssd_configs(flag.clone(), env.clone(), use_spec, &drafter);
            assert_eq!((dir(&v1), dir(&v2)), (None, Some("/flag".into())));
            let (v1, v2) = inkling_ssd_configs(None, env.clone(), use_spec, &drafter);
            assert_eq!((dir(&v1), dir(&v2)), (None, Some("/env".into())));
            let (v1, v2) = inkling_ssd_configs(None, None, use_spec, &drafter);
            assert!(v1.is_none() && v2.is_none());
        }
    }

    #[test]
    fn inkling_checkpoints_are_unsupported_with_dflash2() {
        let ssd = Some(SsdCacheConfig::new("/flag", 1));
        let (v1, v2) = inkling_ssd_configs(ssd, None, true, &DrafterChoice::Dflash2(None));
        assert!(v1.is_some() && v2.is_none());
        assert!(matches!(qwen_cli::enabled(v2), Err(CheckpointError::Unsupported)));
    }

    #[test]
    fn inkling_identity_covers_everything_that_shapes_the_state() {
        let dir = env::temp_dir().join(format!("bare-inkling-identity-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir(&dir).unwrap();
        fs::write(dir.join("model-00001-of-00001.safetensors"), b"weights").unwrap();
        fs::write(dir.join("mtp.safetensors"), b"drafter").unwrap();
        let identity = |exact, fp8, native, dspark, adapter| {
            inkling_identity(&dir, ExecMode::Exact, exact, fp8, native, dspark, adapter).unwrap()
        };
        let target = identity(true, false, false, false, [0; 16]);
        assert_eq!(target.exec_mode, ExecModeWire::Exact);
        assert_eq!((target.quant_flags, target.drafter_fp), (0, [0; 16]));
        let dspark = identity(false, true, true, true, [7; 16]);
        assert_eq!(dspark.exec_mode, ExecModeWire::Fast);
        assert_eq!(
            dspark.quant_flags,
            quant_flags::FP8_DENSE
                | quant_flags::MMA_PREFILL
                | quant_flags::NATIVE_MOE
                | quant_flags::HAS_DRAFTER
        );
        assert_ne!(dspark.drafter_fp, [0; 16]);
        assert_eq!(dspark.adapter_fp, [7; 16]);
        assert_eq!(dspark.model_fingerprint, target.model_fingerprint);
        let fast = inkling_identity(&dir, ExecMode::Fast, true, false, false, false, [0; 16]).unwrap();
        assert_eq!(fast.exec_mode, ExecModeWire::Fast);

        // The adapter only accepts an identity whose drafter matches the engine's.
        let mut layout = Inkling2V2Layout {
            vocab_size: 4,
            hidden_size: 8,
            num_kv_heads: 1,
            head_dim: 4,
            max_seq_len: 192,
            kv_caps: vec![192, 16, 192],
            drafter: None,
        };
        assert!(layout.compat_spec(&target).is_ok() && layout.compat_spec(&dspark).is_err());
        layout.drafter = Some((1, 8));
        assert!(layout.compat_spec(&target).is_err() && layout.compat_spec(&dspark).is_ok());

        fs::write(dir.join("mtp.safetensors"), b"another drafter").unwrap();
        let other = identity(false, true, true, true, [7; 16]);
        assert_ne!(other.drafter_fp, dspark.drafter_fp);
        assert_eq!(other.model_fingerprint, dspark.model_fingerprint);
        fs::write(dir.join("model-00001-of-00001.safetensors"), b"other weights").unwrap();
        assert_ne!(identity(true, false, false, false, [0; 16]).model_fingerprint, target.model_fingerprint);
        fs::remove_dir_all(dir).unwrap();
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
    fn only_muse_glimmer_serves_two_lanes_by_default() {
        let muse = |requested| resolve_serve_batch_lanes(ModelKind::MuseGlimmer, requested);
        assert_eq!(muse(None), 2);
        assert_eq!(muse(Some(1)), 1);
        assert_eq!(muse(Some(4)), 4);
        for kind in [ModelKind::Qwen4Moe, ModelKind::Inkling, ModelKind::Qwen35, ModelKind::Qwen3Moe] {
            assert_eq!(resolve_serve_batch_lanes(kind, None), 1, "{kind:?}");
            assert_eq!(resolve_serve_batch_lanes(kind, Some(1)), 1, "{kind:?}");
            assert_eq!(resolve_serve_batch_lanes(kind, Some(4)), 4, "{kind:?}");
        }
    }

    #[test]
    fn serve_accepts_multilane_lora_without_clamping() {
        assert_eq!(resolve_serve_batch_lanes(ModelKind::Qwen4Moe, Some(4)), 4);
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
    fn nemochonk_serve_validates_batch_lanes_one_to_four() {
        let dir = std::env::temp_dir().join(format!(
            "bare-nemochonk-lanes-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(
            dir.join("params.json"),
            r#"{"hybrid_layer_pattern":"M-","gdp":{},"residual":{"wide_residual":{}}}"#,
        )
        .unwrap();
        let err = run_serve(&[
            dir.to_string_lossy().into_owned(),
            "--batch-lanes".into(),
            "5".into(),
        ])
        .unwrap_err();
        let _ = std::fs::remove_dir_all(&dir);
        assert!(err.contains("1..=4"), "{err}");
    }

    #[test]
    fn serve_help_lists_every_serve_flag_and_lines_stay_short() {
        for flag in [
            "--spec", "--drafter", "--draft-steps", "--draft-temp-scale", "--fp8-dense", "--shortlist-len",
            "--no-shortlist", "--exact-prefill", "--max-seq-len", "--batch-lanes",
            "--prefix-slots", "--lora", "--default-lora", "--lora-scale", "--lora-merge",
            "--ssd-cache-dir", "--ssd-cache-gb", "--prefix-cache-ram-percent", "--host",
            "--port", "--api-key", "--cors-origin", "--max-queue", "--max-connections",
            "--max-connections-per-ip", "--first-byte-timeout-ms", "--body-grace-ms",
            "--body-min-bytes-per-sec", "--verbose", "--no-color", "--theme",
            "--default-temperature", "--default-top-p", "--default-top-k",
            "--default-min-p", "--default-presence-penalty", "--default-repetition-penalty",
            "BARE_DEFAULT_TEMPERATURE", "BARE_DEFAULT_TOP_P", "BARE_DEFAULT_TOP_K",
            "BARE_DEFAULT_MIN_P",
            "BARE_DEFAULT_PRESENCE_PENALTY", "BARE_DEFAULT_REPETITION_PENALTY",
            "--vmm-kv", "--no-vmm-kv", "--vmm-shrink", "BARE_DISABLE_VMM=1",
        ] {
            assert!(SERVE_HELP.contains(flag), "{flag}");
        }
        for help in [SERVE_HELP, DIAG_HELP, CACHE_HELP] {
            assert!(help.lines().all(|line| line.chars().count() <= 90), "{help}");
        }
        assert!(run_serve(&["--help".to_owned()]).is_ok());
        assert!(run_diag(&["--help".to_owned()]).is_ok());
        assert!(SERVE_HELP.contains(
            "Release unused 2 MiB VMM KV granules back to the OS on reset"
        ));
        assert!(SERVE_HELP.contains(
            "--shortlist-len 0 uses the full head on Inkling and NemoChonk. Qwen4 needs N >= 7."
        ));
    }

    #[test]
    fn serve_rejects_max_queue_zero() {
        let err = run_serve(&["--max-queue".into(), "0".into()]).unwrap_err();
        assert!(
            err.contains("--max-queue must be a positive integer"),
            "{err}"
        );
    }

    #[test]
    fn qwen4_shortlist_rejects_values_below_seven() {
        assert!(check_qwen4_shortlist(ModelKind::Qwen4Moe, Some(0), false).is_err());
        assert!(check_qwen4_shortlist(ModelKind::Qwen4Moe, Some(6), false).is_err());
        assert!(check_qwen4_shortlist(ModelKind::Qwen4Moe, Some(7), false).is_ok());
        assert!(check_qwen4_shortlist(ModelKind::Qwen4Moe, Some(0), true).is_ok());
        assert!(check_qwen4_shortlist(ModelKind::Inkling, Some(0), false).is_ok());
        assert!(check_qwen4_shortlist(ModelKind::NemoChonk, Some(0), false).is_ok());
    }

    // Only conflicts, `--vmm-shrink` and `--help` run here: anything else would
    // change BARE_DISABLE_VMM for the tests running in parallel.
    #[test]
    fn every_engine_command_parses_vmm_flags_and_rejects_conflicts() {
        type Command = fn(&[String]) -> Result<(), String>;
        let commands: [(&str, Command); 6] = [
            ("serve", run_serve),
            ("run", run_inference),
            ("bench", run_bench),
            ("chat", run_chat),
            ("diag", run_diag),
            ("inspect", run_inspect),
        ];
        for (name, command) in commands {
            for flags in [["--vmm-kv", "--no-vmm-kv"], ["--no-vmm-kv", "--vmm-kv"]] {
                let error = command(&flags.map(String::from)).unwrap_err();
                assert!(error.contains("--vmm-kv and --no-vmm-kv"), "{name}: {error}");
            }
            let result = command(&["--vmm-shrink", "--help"].map(String::from));
            assert!(result.is_ok(), "{name}: {result:?}");
        }
        // Without a model, chat and bench talk to a server that is already configured.
        let shrink = ["--vmm-shrink".to_owned()];
        assert!(run_chat(&shrink).unwrap_err().contains("standalone mode"));
        assert!(run_bench(&shrink).unwrap_err().contains("--vmm-shrink"));
    }

    #[test]
    fn help_documents_vmm_flags() {
        let top = top_level_help();
        for help in [top.as_str(), DIAG_HELP] {
            for text in ["--vmm-kv", "--no-vmm-kv", "--vmm-shrink", "BARE_DISABLE_VMM=1"] {
                assert!(help.contains(text), "{text}");
            }
        }
    }

    #[test]
    fn cache_without_an_action_explains_the_choices() {
        let mut out = Vec::new();
        let error = cache_command(&[], &mut out).unwrap_err();
        assert!(error.contains("status, clear or prune"), "{error}");
        let error = cache_command(&["wipe".to_owned()], &mut out).unwrap_err();
        assert!(error.starts_with("unknown cache action wipe"), "{error}");
        cache_command(&["--help".to_owned()], &mut out).unwrap();
        assert!(String::from_utf8(out).unwrap().contains("bare cache prune"));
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

#[cfg(test)]
mod bench_http_tests {
    use super::*;
    use std::io::{IsTerminal, Read, Write};
    use std::net::{TcpListener, TcpStream};
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::{Arc, Mutex};
    use std::thread;

    struct Captured {
        method: String,
        path: String,
        headers: String,
        body: String,
    }

    /// Loopback stand-in for `bare serve`: `/v1/models`, SSE chat, and `/telemetry/v1`.
    fn spawn_mock(monitor_ok: bool, integrated: bool) -> (String, Arc<Mutex<Vec<Captured>>>) {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let address = listener.local_addr().unwrap();
        listener.set_nonblocking(true).unwrap();
        let captured = Arc::new(Mutex::new(Vec::new()));
        let log = Arc::clone(&captured);
        thread::spawn(move || {
            let started = Instant::now();
            let mut idle = Instant::now();
            let mut seen = false;
            loop {
                match listener.accept() {
                    Ok((stream, _)) => {
                        seen = true;
                        idle = Instant::now();
                        handle_client(stream, &log, monitor_ok, integrated);
                    }
                    Err(error) if error.kind() == std::io::ErrorKind::WouldBlock => {
                        if seen && idle.elapsed() > Duration::from_secs(5) {
                            break;
                        }
                        if started.elapsed() > Duration::from_secs(20) {
                            break;
                        }
                        thread::sleep(Duration::from_millis(5));
                    }
                    Err(_) => break,
                }
            }
        });
        (format!("http://{address}"), captured)
    }

    fn handle_client(
        mut stream: TcpStream,
        log: &Mutex<Vec<Captured>>,
        monitor_ok: bool,
        integrated: bool,
    ) {
        stream.set_nonblocking(false).ok();
        stream.set_read_timeout(Some(Duration::from_secs(2))).ok();
        let Some((method, path, headers, body)) = read_request(&mut stream) else {
            return;
        };
        log.lock().unwrap().push(Captured {
            method: method.clone(),
            path: path.clone(),
            headers,
            body: body.clone(),
        });
        let response = match (method.as_str(), path.as_str()) {
            ("GET", "/v1/models") => http_ok(
                "application/json",
                r#"{"object":"list","data":[{"id":""},{"id":"hermes-live"}]}"#,
            ),
            ("POST", "/v1/chat/completions") => {
                http_ok("text/event-stream", &chat_sse(&body, integrated))
            }
            ("GET", "/telemetry/v1") if monitor_ok => http_ok(
                "application/json",
                r#"{"instance_id":"mock","sample_ms":1,"model":"hermes-live","output_tokens_total":513,"prefill_tokens_total":2160,"active_requests":0,"queued_requests":0,"memory":{"total_bytes":137438953472,"available_bytes":55834574848},"gpu_power_mw":36800,"recent_requests":[]}"#,
            ),
            _ => http_response(
                "404 Not Found",
                "application/json",
                r#"{"error":{"message":"not found"}}"#,
            ),
        };
        let _ = stream.write_all(&response);
    }

    fn chat_sse(body: &str, integrated: bool) -> String {
        let req: serde_json::Value = serde_json::from_str(body).unwrap_or_default();
        let max_tokens = req["max_tokens"].as_u64().unwrap_or(256);
        let prompt = req["messages"][0]["content"].as_str().unwrap_or("");
        // The wire contract only reports decode energy when completion_tokens > 1, so the
        // 1-token prefill probe always omits the four integrated fields.
        let energy = |joules: f64, eff: f64| {
            if integrated && max_tokens > 1 {
                format!(
                    ",\"decode_gpu_joules\":{joules},\"decode_gpu_watts\":36.8,\
                     \"gpu_tok_per_j\":{eff},\"gpu_energy_method\":\"nvml_integrated\""
                )
            } else {
                String::new()
            }
        };
        if max_tokens == 1 {
            "data: {\"choices\":[{\"delta\":{\"content\":\"OK\"}}]}\n\n\
             data: {\"choices\":[],\"usage\":{\"prompt_tokens\":2048,\"completion_tokens\":1,\"prompt_tokens_details\":{\"cached_tokens\":0},\"ttft_ms\":1422.2222222222222,\"decode_tok_s\":0.0,\"accept_rate_pct\":0,\"mean_k\":0}}\n\n\
             data: [DONE]\n\n"
                .to_owned()
        } else if prompt.contains("technically grounded essay") {
            format!(
                "data: {{\"choices\":[{{\"delta\":{{\"content\":\"prose\"}}}}]}}\n\n\
                 data: {{\"choices\":[],\"usage\":{{\"prompt_tokens\":56,\"completion_tokens\":{max_tokens},\"prompt_tokens_details\":{{\"cached_tokens\":0}},\"ttft_ms\":80,\"decode_tok_s\":82.4,\"accept_rate_pct\":0,\"mean_k\":0{}}}}}\n\n\
                 data: [DONE]\n\n",
                energy(114.0, 2.24)
            )
        } else {
            format!(
                "data: {{\"choices\":[{{\"delta\":{{\"content\":\"hello\"}}}}]}}\n\n\
                 data: {{\"choices\":[],\"usage\":{{\"prompt_tokens\":42,\"completion_tokens\":{max_tokens},\"prompt_tokens_details\":{{\"cached_tokens\":0}},\"ttft_ms\":75,\"decode_tok_s\":146.0,\"accept_rate_pct\":0,\"mean_k\":0{}}}}}\n\n\
                 data: [DONE]\n\n",
                energy(64.3, 3.97)
            )
        }
    }

    fn http_ok(content_type: &str, body: &str) -> Vec<u8> {
        http_response("200 OK", content_type, body)
    }

    fn http_response(status: &str, content_type: &str, body: &str) -> Vec<u8> {
        let header = format!(
            "HTTP/1.1 {status}\r\nContent-Type: {content_type}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
            body.len()
        );
        let mut bytes = header.into_bytes();
        bytes.extend_from_slice(body.as_bytes());
        bytes
    }

    fn read_request(stream: &mut TcpStream) -> Option<(String, String, String, String)> {
        let mut buf = Vec::new();
        let mut tmp = [0_u8; 2048];
        loop {
            match stream.read(&mut tmp) {
                Ok(0) => return None,
                Ok(n) => buf.extend_from_slice(&tmp[..n]),
                Err(_) => return None,
            }
            let Some(end) = buf.windows(4).position(|window| window == b"\r\n\r\n") else {
                if buf.len() > 1024 * 1024 {
                    return None;
                }
                continue;
            };
            let header_end = end + 4;
            let headers = String::from_utf8_lossy(&buf[..header_end]).into_owned();
            let length = content_length(&headers);
            while buf.len() < header_end + length {
                match stream.read(&mut tmp) {
                    Ok(0) | Err(_) => break,
                    Ok(n) => buf.extend_from_slice(&tmp[..n]),
                }
            }
            let body_end = (header_end + length).min(buf.len());
            let body = String::from_utf8_lossy(&buf[header_end..body_end]).into_owned();
            let request = headers.lines().next().unwrap_or("");
            let mut parts = request.split_whitespace();
            let method = parts.next().unwrap_or("").to_owned();
            let path = parts.next().unwrap_or("").to_owned();
            return Some((method, path, headers, body));
        }
    }

    fn content_length(headers: &str) -> usize {
        for line in headers.lines() {
            let Some((name, value)) = line.split_once(':') else {
                continue;
            };
            if name.eq_ignore_ascii_case("content-length") {
                return value.trim().parse().unwrap_or(0);
            }
        }
        0
    }

    fn args(parts: &[&str]) -> Vec<String> {
        parts.iter().map(|part| (*part).to_owned()).collect()
    }

    fn json_line(text: &str) -> serde_json::Value {
        let line = text
            .lines()
            .find(|line| line.starts_with("BARE_BENCH_JSON "))
            .expect("json line");
        serde_json::from_str(&line["BARE_BENCH_JSON ".len()..]).unwrap()
    }

    #[test]
    fn top_level_help_lists_monitor_and_the_updated_bench_command() {
        let help = top_level_help();
        assert!(
            help.contains("bench    Benchmark a running server or use bare bench <model> locally")
        );
        assert!(
            help.contains("xray     Watch where each token comes from")
                && help.contains("monitor  Watch live throughput, unified memory, and recent requests")
        );
        let bench_help = bench_output(&args(&["--help"])).unwrap();
        assert!(bench_help.contains("bare bench [<model>]"));
        assert!(bench_help.contains("Benchmark a running HTTP server or a locally loaded model"));
        assert!(bench_help.contains("--url"));
        assert!(bench_help.contains("--api-key"));
        assert!(bench_help.contains("--model"));
        assert!(bench_help.contains("--json"));
        assert!(bench_help.contains("--no-color"));
        assert!(bench_help.contains("--reasoning-effort"));
    }

    #[test]
    fn local_engine_flags_require_a_model_path() {
        let cases: &[&[&str]] = &[
            &["--fp8-dense"],
            &["--spec"],
            &["--drafter", "dflash2"],
            &["--exact-prefill"],
            &["--prefill-chunk", "32"],
            &["--max-seq-len", "512"],
            &["--max-mem-gb", "8"],
            &["--os-reserve-gb", "2"],
            &["--verify-baseline"],
            &["--lora", "a=/tmp/a"],
            &["--default-lora", "a"],
            &["--lora-scale", "1.5"],
            &["--lora-merge"],
            &["--shortlist-len", "128"],
            &["--no-shortlist"],
            &["--ssd-cache-dir", "/tmp"],
            &["--draft-steps", "2"],
            &["--json-schema", "{}"],
        ];
        for case in cases {
            let error = bench_output(&args(case)).unwrap_err();
            assert!(error.contains("usage: bare bench"), "{case:?} -> {error}");
            assert!(error.contains("running server"), "{case:?} -> {error}");
        }
    }

    #[test]
    fn http_flags_cannot_be_combined_with_a_model_path() {
        for (flag, value) in [
            ("--url", "http://127.0.0.1:9"),
            ("--api-key", "secret"),
            ("--model", "hermes"),
        ] {
            let error = bench_output(&args(&[flag, value, "/tmp/not-a-bare-model"])).unwrap_err();
            assert!(
                error.contains(&format!(
                    "{flag} cannot be combined with <model_dir_or_hf_repo>"
                )),
                "{flag} -> {error}"
            );
            assert!(error.contains("Omit the model path"), "{flag} -> {error}");
        }
        let error = bench_output(&args(&[
            "--reasoning-effort",
            "high",
            "/tmp/not-a-bare-model",
        ]))
        .unwrap_err();
        assert!(error.contains("--reasoning-effort requires --chat"));
    }

    #[test]
    fn connect_failure_names_the_url_and_the_local_alternative() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        drop(listener);
        let url = format!("http://127.0.0.1:{port}");
        let error = bench_output(&args(&["--url", &url])).unwrap_err();
        assert!(error.contains(&format!("Could not connect to {url}")));
        assert!(error.contains(
            "Start bare serve <model> or run bare bench <model_dir_or_hf_repo> directly."
        ));
    }

    #[test]
    fn http_bench_discovers_the_server_and_renders_without_json_by_default() {
        let (url, log) = spawn_mock(true, false);
        let text = bench_output(&args(&["--url", &url, "--no-color"])).unwrap();
        assert!(text.contains("BARE / BENCH"));
        assert!(text.contains("● COMPLETED"));
        assert!(text.contains("hermes-live"));
        assert!(text.contains(&url) && text.contains("256 tokens   ·   0 warmups   ·   1 iteration"));
        assert!(text.contains("CODE"));
        assert!(text.contains("146.0 tok/s"));
        assert!(text.contains("PROSE"));
        assert!(text.contains("82.4 tok/s"));
        assert!(text.contains("PREFILL 2K"));
        assert!(text.contains("1,440.0 tok/s"));
        assert!(text.contains("2,048 tokens"));
        assert!(text.contains("Cold · 2,048 tokens · 0 reused"));
        assert!(text.contains("Acceptance"));
        assert!(text.contains("76.0 / 128.0 GiB"));
        assert!(text.contains("36.8 W"));
        assert!(text.contains("GPU tok/J · snapshot"));
        assert!(!text.contains("GPU tok/J · NVML"));
        assert!(text.contains("WORKLOADS"));
        assert!(text.contains("Prefill 2K"));
        assert!(text.contains("Code"));
        assert!(text.contains("Prose"));
        assert!(!text.contains("BARE_BENCH_JSON"));
        assert!(!text.contains('\u{1b}'));
        assert!(!text.contains("0.0% accept"));
        assert!(!text.contains("mean_k"));

        let posts: Vec<serde_json::Value> = log
            .lock()
            .unwrap()
            .iter()
            .filter(|item| item.method == "POST")
            .map(|item| serde_json::from_str(&item.body).unwrap())
            .collect();
        assert_eq!(posts.len(), 3);
        assert_eq!(posts[0]["model"], serde_json::json!("hermes-live"));
        assert_eq!(posts[0]["max_tokens"], serde_json::json!(1));
        assert_eq!(posts[1]["max_tokens"], serde_json::json!(256));
        assert_eq!(posts[2]["max_tokens"], serde_json::json!(256));
        for post in &posts {
            assert_eq!(post["temperature"], serde_json::json!(0.0));
            assert_eq!(post["stream"], serde_json::json!(true));
            assert_eq!(
                post["stream_options"]["include_usage"],
                serde_json::json!(true)
            );
            assert_eq!(post["reasoning_effort"], serde_json::json!("off"));
        }
        let prefill_prompt = posts[0]["messages"][0]["content"].as_str().unwrap();
        let code_prompt = posts[1]["messages"][0]["content"].as_str().unwrap();
        let prose_prompt = posts[2]["messages"][0]["content"].as_str().unwrap();
        assert!(prefill_prompt.contains("Module stage_0020"));
        assert!(code_prompt.starts_with("[bench-"));
        assert!(code_prompt.contains("LRU cache"));
        assert!(prose_prompt.starts_with("[bench-"));
        assert!(prose_prompt.contains("technically grounded essay"));
        assert!(log
            .lock()
            .unwrap()
            .iter()
            .any(|item| item.method == "GET" && item.path == "/v1/models"));
        assert!(log
            .lock()
            .unwrap()
            .iter()
            .any(|item| item.method == "GET" && item.path == "/telemetry/v1"));

        let plain = bench_output(&args(&["--url", &url])).unwrap();
        if !std::io::stdout().is_terminal() || std::env::var_os("NO_COLOR").is_some() {
            assert!(!plain.contains('\u{1b}'), "non-TTY output must stay plain");
        }
        assert!(!plain.contains("BARE_BENCH_JSON"));

        let json_text = bench_output(&args(&["--url", &url, "--json", "--no-color"])).unwrap();
        assert!(json_text.contains("BARE / BENCH"));
        let json = json_line(&json_text);
        assert_eq!(json["model"], serde_json::json!("hermes-live"));
        assert_eq!(json["endpoint"], serde_json::json!(url));
        assert_eq!(json["decode_tok_s"], serde_json::json!(146.0));
        assert_eq!(json["code_decode_tok_s"], serde_json::json!(146.0));
        assert_eq!(json["prose_decode_tok_s"], serde_json::json!(82.4));
        assert_eq!(json["prefill_2k_tokens"], serde_json::json!(2048));
        assert_eq!(json["prompt_tokens"], serde_json::json!(2048));
        assert_eq!(json["cached_tokens"], serde_json::json!(0));
        assert_eq!(json["completion_tokens"], serde_json::json!(256));
        assert_eq!(json["spec"], serde_json::json!(false));
        assert_eq!(json["warmup"], serde_json::json!(0));
        assert_eq!(json["iters"], serde_json::json!(1));
        // Snapshot-only server: 1 Hz /telemetry/v1 power is labelled honestly.
        assert_eq!(json["gpu_power_source"], serde_json::json!("NVML"));
        assert_eq!(json["gpu_power_scope"], serde_json::json!("gpu_only"));
        assert_eq!(json["gpu_energy_method"], serde_json::json!("snapshot"));
        assert!(json["code_gpu_tok_per_j"].is_null());
        assert!(json["prose_gpu_tok_per_j"].is_null());
    }

    #[test]
    fn http_bench_integrated_energy_never_cross_contaminates_code_and_prose() {
        let (url, _) = spawn_mock(true, true);
        let text = bench_output(&args(&["--url", &url, "--json", "--no-color"])).unwrap();
        assert!(text.contains("GPU ENERGY"), "{text}");
        assert!(text.contains("3.97 GPU tok/J · NVML"), "{text}");
        assert!(text.contains("36.8 W"), "{text}");
        assert!(!text.contains("· snapshot"), "{text}");
        // Every visible line of the energy tile fits inside its 80/92-column column.
        let energy_line = text
            .lines()
            .find(|line| line.contains("GPU tok/J · NVML"))
            .unwrap();
        assert!(energy_line.chars().count() <= 92);

        let json = json_line(&text);
        assert_eq!(json["gpu_power_source"], serde_json::json!("NVML"));
        assert_eq!(json["gpu_power_scope"], serde_json::json!("gpu_only"));
        assert_eq!(json["gpu_energy_method"], serde_json::json!("time_integrated"));
        assert_eq!(json["code_decode_gpu_joules"], serde_json::json!(64.3));
        assert_eq!(json["code_decode_gpu_watts"], serde_json::json!(36.8));
        assert_eq!(json["code_gpu_tok_per_j"], serde_json::json!(3.97));
        assert_eq!(json["prose_decode_gpu_joules"], serde_json::json!(114.0));
        assert_eq!(json["prose_gpu_tok_per_j"], serde_json::json!(2.24));
        assert_eq!(json["gpu_tok_per_j"], serde_json::json!(3.97));
        assert_ne!(json["code_gpu_tok_per_j"], json["prose_gpu_tok_per_j"]);

        // Single-prompt mode prefers integrated watts and shows integrated Joules.
        let (url2, _) = spawn_mock(true, true);
        let single = bench_output(&args(&[
            "--url",
            &url2,
            "--prompt",
            "Write a short greeting.",
            "--json",
            "--no-color",
        ]))
        .unwrap();
        assert!(single.contains("GPU tok/J · NVML"), "{single}");
        assert!(single.contains("64.3 J"), "{single}");
        assert!(single.contains("36.8 W"), "{single}");
        assert!(!single.contains("· snapshot"), "{single}");
        let single_json = json_line(&single);
        assert_eq!(single_json["gpu_energy_method"], serde_json::json!("time_integrated"));
        assert_eq!(single_json["gpu_tok_per_j"], serde_json::json!(3.97));
        assert_eq!(single_json["samples"][0]["decode_gpu_joules"], serde_json::json!(64.3));
    }

    #[test]
    fn http_bench_keeps_explicit_tokens_and_accepts_reasoning_without_chat() {
        let (url, log) = spawn_mock(false, false);
        let text = bench_output(&args(&[
            "--url",
            &url,
            "--prompt",
            "Write a short greeting.",
            "--tokens",
            "64",
            "--warmup",
            "1",
            "--iters",
            "2",
            "--api-key",
            "secret-key",
            "--model",
            "custom-id",
            "--reasoning-effort",
            "high",
            "--no-color",
        ]))
        .unwrap();
        assert!(text.contains(&url) && text.contains("1 warmup   ·   2 iterations"));
        assert!(text.contains("RUN SUMMARY"));
        assert!(text.contains("ITERATIONS"));
        assert!(!text.contains("GPU POWER"));
        assert!(!text.contains("76.0 / 128.0 GiB"));
        assert!(text.contains("custom-id"));
        assert!(!text.contains('\u{1b}'));

        let captured = log.lock().unwrap();
        let posts: Vec<&Captured> = captured
            .iter()
            .filter(|item| item.method == "POST")
            .collect();
        assert_eq!(posts.len(), 3);
        for post in &posts {
            assert!(post.headers.contains("Authorization: Bearer secret-key"));
            let body: serde_json::Value = serde_json::from_str(&post.body).unwrap();
            assert_eq!(body["model"], serde_json::json!("custom-id"));
            assert_eq!(body["reasoning_effort"], serde_json::json!("high"));
            assert_eq!(
                body["messages"][0]["content"],
                serde_json::json!("Write a short greeting.")
            );
            assert!(!post.body.contains("\"chat\""));
        }
        let warmup: serde_json::Value = serde_json::from_str(&posts[0].body).unwrap();
        let timed: serde_json::Value = serde_json::from_str(&posts[1].body).unwrap();
        assert_eq!(warmup["max_tokens"], serde_json::json!(16));
        assert_eq!(timed["max_tokens"], serde_json::json!(64));
        assert_ne!(timed["max_tokens"], serde_json::json!(256));
    }

    /// Loopback server exposing a deterministic tokenizer (chars / 4) where chat completions
    /// add the 5-token chat-template framing, so exact `--ctx` calibration is testable.
    fn spawn_ctx_mock(max_ctx: Option<usize>) -> (String, Arc<Mutex<Vec<Captured>>>) {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let address = listener.local_addr().unwrap();
        listener.set_nonblocking(true).unwrap();
        let captured = Arc::new(Mutex::new(Vec::new()));
        let log = Arc::clone(&captured);
        let calls = Arc::new(AtomicUsize::new(0));
        let chat_calls = Arc::clone(&calls);
        thread::spawn(move || {
            let mut idle = Instant::now();
            let mut seen = false;
            loop {
                match listener.accept() {
                    Ok((stream, _)) => {
                        seen = true;
                        idle = Instant::now();
                        handle_ctx_client(stream, &log, max_ctx, &chat_calls);
                    }
                    Err(error) if error.kind() == std::io::ErrorKind::WouldBlock => {
                        if seen && idle.elapsed() > Duration::from_secs(5) {
                            break;
                        }
                        thread::sleep(Duration::from_millis(5));
                    }
                    Err(_) => break,
                }
            }
        });
        (format!("http://{address}"), captured)
    }

    fn counted_tokens(body: &str) -> usize {
        let request: serde_json::Value = serde_json::from_str(body).unwrap_or_default();
        let prompt = request["messages"][0]["content"].as_str().unwrap_or("");
        (prompt.len() / 4).max(1)
    }

    fn handle_ctx_client(
        mut stream: TcpStream,
        log: &Mutex<Vec<Captured>>,
        max_ctx: Option<usize>,
        calls: &AtomicUsize,
    ) {
        stream.set_nonblocking(false).ok();
        stream.set_read_timeout(Some(Duration::from_secs(2))).ok();
        let Some((method, path, headers, body)) = read_request(&mut stream) else {
            return;
        };
        log.lock().unwrap().push(Captured {
            method: method.clone(),
            path: path.clone(),
            headers,
            body: body.clone(),
        });
        let response = match (method.as_str(), path.as_str()) {
            ("GET", "/v1/models") => {
                http_ok("application/json", r#"{"data":[{"id":"ctx-live"}],"default_reasoning_effort":0.99}"#)
            }
            ("POST", "/v1/messages/count_tokens") => {
                let count = counted_tokens(&body);
                http_ok(
                    "application/json",
                    &format!(r#"{{"input_tokens":{count}}}"#),
                )
            }
            ("POST", "/v1/chat/completions") => {
                let prompt_tokens = counted_tokens(&body) + 5;
                let max_tokens = serde_json::from_str::<serde_json::Value>(&body)
                    .unwrap_or_default()["max_tokens"]
                    .as_u64()
                    .unwrap_or(256);
                let call = calls.fetch_add(1, Ordering::Relaxed);
                let decode = 100.0 + ((call % 3) as f64) * 10.0;
                // Three timed iterations cycle through 2.0/2.5/3.0 J and 50/55/60 tok/J,
                // so the reported median must be 2.5 J / 14.5 W / 55.0 tok/J.
                let energy = if max_tokens > 1 {
                    let joules = 2.0 + ((call % 3) as f64) * 0.5;
                    let watts = 14.0 + ((call % 3) as f64) * 0.5;
                    let tok_per_j = 50.0 + ((call % 3) as f64) * 5.0;
                    format!(
                        ",\"decode_gpu_joules\":{joules},\"decode_gpu_watts\":{watts},\
                         \"gpu_tok_per_j\":{tok_per_j},\"gpu_energy_method\":\"nvml_integrated\""
                    )
                } else {
                    String::new()
                };
                http_ok(
                    "text/event-stream",
                    &format!(
                        "data: {{\"choices\":[{{\"delta\":{{\"content\":\"text\"}}}}]}}\n\n\
                         data: {{\"choices\":[],\"usage\":{{\"prompt_tokens\":{prompt_tokens},\"completion_tokens\":{max_tokens},\"prompt_tokens_details\":{{\"cached_tokens\":0}},\"ttft_ms\":100,\"decode_tok_s\":{decode},\"accept_rate_pct\":80,\"mean_k\":4{energy}}}}}\n\n\
                         data: [DONE]\n\n"
                    ),
                )
            }
            ("GET", "/telemetry/v1") => {
                let limit = max_ctx
                    .map(|value| format!(r#","max_seq_len":{value}"#))
                    .unwrap_or_default();
                http_ok(
                    "application/json",
                    &format!(
                        r#"{{"instance_id":"mock","sample_ms":1,"model":"ctx-live","output_tokens_total":0,"active_requests":0,"queued_requests":0{limit},"recent_requests":[]}}"#
                    ),
                )
            }
            _ => http_response(
                "404 Not Found",
                "application/json",
                r#"{"error":{"message":"not found"}}"#,
            ),
        };
        let _ = stream.write_all(&response);
    }

    #[test]
    fn muse_glimmer_http_bench_respects_server_effort_and_explicit_overrides() {
        let (url, log) = spawn_ctx_mock(Some(2048));
        bench_output(&args(&["--url", &url, "--prompt", "hello"])).unwrap();
        bench_output(&args(&["--url", &url, "--ctx", "128", "--iters", "1"])).unwrap();
        bench_output(&args(&["--url", &url, "--prompt", "hello", "--reasoning-effort", "low"])).unwrap();
        let requests: Vec<serde_json::Value> = log.lock().unwrap().iter()
            .filter(|item| item.path == "/v1/chat/completions")
            .map(|item| serde_json::from_str(&item.body).unwrap())
            .collect();
        // Single prompt, calibration probe, measured sweep, explicit override.
        assert_eq!(requests.len(), 4);
        for request in &requests[..3] {
            assert!(request.get("reasoning_effort").is_none(), "{request}");
        }
        assert_eq!(requests[3]["reasoning_effort"], "low");
    }

    #[test]
    fn ctx_sweep_is_exact_cold_median_and_exports_valid_json() {
        let (url, log) = spawn_ctx_mock(Some(200));
        let path = std::env::temp_dir().join(format!("bare-ctx-sweep-{}.json", std::process::id()));
        let path_text = path.to_string_lossy().into_owned();
        let text = bench_output(&args(&[
            "--url",
            &url,
            "--ctx",
            "128,256",
            "--tokens",
            "2",
            "--iters",
            "3",
            "--json-out",
            &path_text,
            "--no-color",
        ]))
        .unwrap();
        assert!(text.contains("CONTEXT SWEEP"), "{text}");
        assert!(text.contains("128 → 130"), "{text}");
        assert!(text.contains("GPU tok/J"), "{text}");
        assert!(text.contains("55.00"), "{text}");
        assert!(text.contains("SKIPPED"), "{text}");
        assert!(text.contains("exceeds max context 200"), "{text}");
        assert!(text.contains("ctx-live"), "{text}");
        assert!(text.contains("unknown   ·   DFlash2"), "{text}");
        assert!(text.contains("DFlash2 / spec on"), "{text}");
        assert!(text.contains("bare v0.14.0"), "{text}");
        assert!(!text.contains("BARE_BENCH_JSON"));

        let report: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
        assert_eq!(report["model"], serde_json::json!("ctx-live"));
        assert_eq!(report["quant"], serde_json::json!("unknown"));
        assert_eq!(report["spec"], serde_json::json!(true));
        assert_eq!(report["bare_version"], serde_json::json!("0.14.0"));
        assert_eq!(report["date"].as_str().unwrap().len(), 10);
        assert_eq!(report["max_ctx"], serde_json::json!(200));
        assert_eq!(report["iters"], serde_json::json!(3));
        assert_eq!(report["gpu_power_source"], serde_json::json!("NVML"));
        assert_eq!(report["gpu_power_scope"], serde_json::json!("gpu_only"));
        assert_eq!(report["gpu_energy_method"], serde_json::json!("time_integrated"));
        let rows = report["rows"].as_array().unwrap();
        assert_eq!(rows.len(), 2);
        assert_eq!(rows[0]["target_ctx"], serde_json::json!(128));
        assert_eq!(rows[0]["ctx_start"], serde_json::json!(128));
        assert_eq!(rows[0]["ctx_end"], serde_json::json!(130));
        assert_eq!(rows[0]["iters"], serde_json::json!(3));
        assert_eq!(rows[0]["decode_tok_s"], serde_json::json!(110.0));
        assert_eq!(rows[0]["ttft_ms"], serde_json::json!(100.0));
        assert_eq!(rows[0]["accept_rate_pct"], serde_json::json!(80.0));
        // Medians across the three cold iterations, not the first or last one.
        assert_eq!(rows[0]["decode_gpu_joules"], serde_json::json!(2.5));
        assert_eq!(rows[0]["decode_gpu_watts"], serde_json::json!(14.5));
        assert_eq!(rows[0]["gpu_tok_per_j"], serde_json::json!(55.0));
        let samples = rows[0]["samples"].as_array().unwrap();
        assert_eq!(samples.len(), 3);
        for sample in samples {
            assert!(sample["decode_gpu_joules"].is_number());
            assert!(sample["decode_gpu_watts"].is_number());
            assert_eq!(sample["gpu_energy_method"], serde_json::json!("nvml_integrated"));
        }
        assert!(rows[1]["skipped_reason"]
            .as_str()
            .unwrap()
            .contains("exceeds max context 200"));

        let prompts: Vec<String> = log
            .lock()
            .unwrap()
            .iter()
            .filter(|item| item.method == "POST" && item.path == "/v1/chat/completions")
            .map(|item| {
                serde_json::from_str::<serde_json::Value>(&item.body).unwrap()["messages"][0]
                    ["content"]
                    .as_str()
                    .unwrap()
                    .to_owned()
            })
            .collect();
        assert_eq!(prompts.len(), 4, "one probe plus three median iterations");
        let nonces: Vec<&str> = prompts
            .iter()
            .map(|prompt| {
                let first = prompt.lines().next().unwrap();
                first
                    .strip_prefix("// bench-")
                    .or_else(|| {
                        first
                            .strip_prefix("[bench-")
                            .and_then(|text| text.strip_suffix(']'))
                    })
                    .unwrap_or(first)
            })
            .collect();
        for (index, nonce) in nonces.iter().enumerate() {
            assert!(!nonce.is_empty(), "prompt must start with a nonce");
            for earlier in &nonces[..index] {
                assert_ne!(nonce, earlier, "every cold run needs a unique nonce");
            }
        }
        std::fs::remove_file(&path).ok();

        // Bare `--json` still emits the machine-readable stdout line for existing scripts.
        let (url2, _) = spawn_ctx_mock(Some(100));
        let json_text = bench_output(&args(&["--url", &url2, "--json", "--no-color"])).unwrap();
        assert_eq!(json_line(&json_text)["model"], serde_json::json!("ctx-live"));

        // `--json <path>` writes the file without polluting stdout.
        let (url3, _) = spawn_ctx_mock(Some(100));
        let path2 = std::env::temp_dir().join(format!("bare-ctx-json-{}.json", std::process::id()));
        let path2_text = path2.to_string_lossy().into_owned();
        let text2 = bench_output(&args(&["--url", &url3, "--json", &path2_text, "--no-color"]))
            .unwrap();
        assert!(!text2.contains("BARE_BENCH_JSON"), "{text2}");
        let saved: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(&path2).unwrap()).unwrap();
        assert_eq!(saved["model"], serde_json::json!("ctx-live"));
        std::fs::remove_file(&path2).ok();

        // Sweeps default to three median iterations when --iters is omitted.
        let (url4, _) = spawn_ctx_mock(Some(200));
        let path3 = std::env::temp_dir().join(format!("bare-ctx-default-{}.json", std::process::id()));
        let path3_text = path3.to_string_lossy().into_owned();
        bench_output(&args(&[
            "--url",
            &url4,
            "--ctx",
            "128",
            "--tokens",
            "1",
            "--json-out",
            &path3_text,
            "--no-color",
        ]))
        .unwrap();
        let default_report: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(&path3).unwrap()).unwrap();
        assert_eq!(default_report["iters"], serde_json::json!(3));
        assert_eq!(
            default_report["rows"][0]["samples"]
                .as_array()
                .unwrap()
                .len(),
            3
        );
        std::fs::remove_file(&path3).ok();
    }
}

#[cfg(test)]
mod sampling_default_cli_tests {
    use super::*;
    use std::collections::HashMap;

    fn env_of(pairs: &[(&str, &str)]) -> impl Fn(&str) -> Option<String> {
        let map: HashMap<String, String> =
            pairs.iter().map(|(k, v)| ((*k).to_owned(), (*v).to_owned())).collect();
        move |key| map.get(key).cloned()
    }

    fn cli(flags: &[&str]) -> Result<SamplingDefaults, String> {
        let args: Vec<String> = flags.iter().map(|s| (*s).to_owned()).collect();
        let mut defaults = SamplingDefaults::default();
        let mut i = 0;
        while i < args.len() {
            let slot = sampling_default_slot(&args[i]).expect("sampling flag");
            let flag = SAMPLING_DEFAULT_FLAGS[slot].0;
            let raw = parse_str_flag(&args, &mut i, flag)?;
            set_sampling_default(&mut defaults, slot, &raw, &format!("{flag} {raw}"))?;
            i += 1;
        }
        Ok(defaults)
    }

    const ENV: [(&str, &str); 5] = [
        ("BARE_DEFAULT_TEMPERATURE", "0.2"),
        ("BARE_DEFAULT_TOP_P", "0.8"),
        ("BARE_DEFAULT_TOP_K", "8"),
        ("BARE_DEFAULT_PRESENCE_PENALTY", "0.0"),
        ("BARE_DEFAULT_REPETITION_PENALTY", "1.0"),
    ];

    #[test]
    fn env_vars_populate_sampling_defaults() {
        let resolved = resolve_sampling_defaults(SamplingDefaults::default(), env_of(&ENV)).unwrap();
        assert_eq!(
            resolved,
            SamplingDefaults {
                temperature: Some(0.2),
                top_p: Some(0.8),
                top_k: Some(8),
                min_p: None,
                presence_penalty: Some(0.0),
                repetition_penalty: Some(1.0),
            }
        );
        let none = resolve_sampling_defaults(SamplingDefaults::default(), env_of(&[])).unwrap();
        assert!(none.is_empty());
        // Empty (or blank) env values count as unset.
        let blank = [("BARE_DEFAULT_TEMPERATURE", ""), ("BARE_DEFAULT_TOP_K", "  ")];
        assert!(resolve_sampling_defaults(SamplingDefaults::default(), env_of(&blank)).unwrap().is_empty());
        let disabled = resolve_sampling_defaults(SamplingDefaults::default(), env_of(&[("BARE_DEFAULT_TOP_K", "-1")]));
        assert_eq!(disabled.unwrap().top_k, Some(0));
    }

    #[test]
    fn cli_flags_override_env_vars() {
        let flags = cli(&["--default-temperature", "0.4", "--default-top-k", "-1"]).unwrap();
        let resolved = resolve_sampling_defaults(flags, env_of(&ENV)).unwrap();
        assert_eq!(resolved.temperature, Some(0.4));
        assert_eq!(resolved.top_k, Some(0));
        assert_eq!((resolved.top_p, resolved.presence_penalty, resolved.repetition_penalty), (Some(0.8), Some(0.0), Some(1.0)));
        let flags = cli(&["--default-top-k", "0"]).unwrap();
        assert_eq!(resolve_sampling_defaults(flags, env_of(&ENV)).unwrap().top_k, Some(0));
        // A flag shadows its env var entirely, so an invalid shadowed value is ignored.
        let flags = cli(&["--default-top-p", "0.9"]).unwrap();
        let resolved = resolve_sampling_defaults(flags, env_of(&[("BARE_DEFAULT_TOP_P", "nope")])).unwrap();
        assert_eq!(resolved.top_p, Some(0.9));
        let flags = cli(&["--default-repetition-penalty", "1.05", "--default-presence-penalty", "-0.5"]).unwrap();
        assert_eq!((flags.repetition_penalty, flags.presence_penalty), (Some(1.05), Some(-0.5)));
    }

    #[test]
    fn invalid_values_fail_with_descriptive_errors() {
        for (flags, needle) in [
            (&["--default-temperature", "2.5"][..], "--default-temperature 2.5"),
            (&["--default-temperature", "NaN"][..], "--default-temperature NaN"),
            (&["--default-top-p", "inf"][..], "--default-top-p inf"),
            (&["--default-top-p", "warm"][..], "expected a number"),
            (&["--default-top-k", "-2"][..], "non-negative integer or -1"),
            (&["--default-top-k", "1.5"][..], "non-negative integer or -1"),
            (&["--default-presence-penalty", "3"][..], "presence_penalty"),
            (&["--default-repetition-penalty", "0"][..], "repetition_penalty"),
            (&["--default-repetition-penalty"][..], "missing value for --default-repetition-penalty"),
        ] {
            let err = cli(flags).unwrap_err();
            assert!(err.contains(needle), "{flags:?}: {err}");
        }
        for (var, value) in [
            ("BARE_DEFAULT_TEMPERATURE", "-1"),
            ("BARE_DEFAULT_TOP_P", "1.01"),
            ("BARE_DEFAULT_TOP_K", "many"),
            ("BARE_DEFAULT_PRESENCE_PENALTY", "inf"),
            ("BARE_DEFAULT_REPETITION_PENALTY", "4.5"),
        ] {
            let err = resolve_sampling_defaults(SamplingDefaults::default(), env_of(&[(var, value)])).unwrap_err();
            assert!(err.starts_with(&format!("invalid {var}={value}")), "{err}");
        }
    }

#[test]
    fn default_min_p_parses_into_sampling_defaults() {
        let flags = cli(&["--default-min-p", "0.005"]).unwrap();
        assert_eq!(flags.min_p, Some(0.005));
        assert_eq!(
            (flags.temperature, flags.top_p, flags.top_k, flags.presence_penalty, flags.repetition_penalty),
            (None, None, None, None, None)
        );
        // Env fallback, then CLI flag wins over env.
        let resolved = resolve_sampling_defaults(
            SamplingDefaults::default(),
            env_of(&[("BARE_DEFAULT_MIN_P", "0.01")]),
        )
        .unwrap();
        assert_eq!(resolved.min_p, Some(0.01));
        let resolved = resolve_sampling_defaults(flags, env_of(&[("BARE_DEFAULT_MIN_P", "0.01")])).unwrap();
        assert_eq!(resolved.min_p, Some(0.005));
        // Bounds: 0 and 1 are valid; outside, NaN, and non-numbers are not.
        assert_eq!(cli(&["--default-min-p", "0"]).unwrap().min_p, Some(0.0));
        assert_eq!(cli(&["--default-min-p", "1"]).unwrap().min_p, Some(1.0));
        for bad in ["1.5", "-0.1", "NaN", "warm"] {
            let err = cli(&["--default-min-p", bad]).unwrap_err();
            assert!(err.contains(&format!("--default-min-p {bad}")), "{bad}: {err}");
        }
        let err = resolve_sampling_defaults(
            SamplingDefaults::default(),
            env_of(&[("BARE_DEFAULT_MIN_P", "1.01")]),
        )
        .unwrap_err();
        assert!(err.starts_with("invalid BARE_DEFAULT_MIN_P=1.01"), "{err}");
    }

    #[test]
    fn serve_rejects_invalid_defaults_before_resolving_the_model() {
        // The model path does not exist: the sampling error must come first.
        for args in [
            ["/nonexistent/bare-model", "--default-temperature", "9"],
            ["/nonexistent/bare-model", "--default-top-k", "-7"],
        ] {
            let args: Vec<String> = args.iter().map(|s| (*s).to_owned()).collect();
            let err = run_serve(&args).unwrap_err();
            assert!(err.contains("--default-"), "{err}");
        }
    }

    #[test]
    fn every_backend_flag_check_accepts_the_sampling_flags() {
        let args: Vec<String> = [
            "model", "--default-temperature", "0.2", "--default-top-p", "0.8", "--default-top-k", "-1",
            "--default-min-p", "0.005", "--default-presence-penalty", "0.0",
            "--default-repetition-penalty", "1.0",
        ]
        .iter()
        .map(|s| (*s).to_owned())
        .collect();
        muse_glimmer_cli::check_flags(&args, false).unwrap();
        muse_glimmer_cli::check_flags(&args, true).unwrap();
        let mut flags = qwen35_cli::TargetOnlyFlags::default();
        for arg in &args {
            flags.observe(arg);
        }
        flags.check().unwrap();
        for (flag, _) in SAMPLING_DEFAULT_FLAGS {
            assert!(args.iter().any(|a| a == flag), "{flag}");
        }
    }
}

#[cfg(test)]
mod dump_features_cli_tests {
    use super::*;

    fn strings(args: &[&str]) -> Vec<String> {
        args.iter().map(|s| (*s).to_owned()).collect()
    }

    fn parse(args: &[&str]) -> (DumpFlags, usize) {
        let args = strings(args);
        let mut flags = DumpFlags::default();
        let mut i = 0;
        while i < args.len() {
            assert!(flags.parse_flag(&args, &mut i).unwrap(), "{args:?}");
            i += 1;
        }
        flags.validate(true, None).unwrap();
        let config = flags.config().unwrap();
        assert_eq!(config.dir, PathBuf::from("/tmp/dump-out"));
        (flags, config.shard_tokens)
    }

    #[test]
    fn dump_flags_default_and_parse() {
        let args = strings(&[
            "--dump-dflash-features",
            "/tmp/dump-out",
            "--dump-shard-tokens",
            "128",
            "--dump-top-k",
            "0",
        ]);
        let mut flags = DumpFlags::default();
        let mut i = 0;
        for expected in [true, true, true] {
            assert_eq!(flags.parse_flag(&args, &mut i).unwrap(), expected);
            i += 1;
        }
        flags.validate(true, None).unwrap();
        let config = flags.config().unwrap();
        assert_eq!(config.dir, PathBuf::from("/tmp/dump-out"));
        assert_eq!(config.shard_tokens, 128);
        assert_eq!(config.top_k, 0);
        assert_eq!(config.corpus, None);

        let (_, shard_tokens) = parse(&["--dump-dflash-features", "/tmp/dump-out"]);
        assert_eq!(shard_tokens, DEFAULT_DUMP_SHARD_TOKENS);
        let mut flags = DumpFlags::default();
        let mut i = 0;
        flags
            .parse_flag(&strings(&["--dump-dflash-features", "/tmp/dump-out"]), &mut i)
            .unwrap();
        assert_eq!(flags.config().unwrap().top_k, DEFAULT_DUMP_TOP_K);
    }

    #[test]
    fn dump_flags_validate_required_combinations_and_values() {
        let flags = DumpFlags::default();
        assert!(!flags.requested());
        flags.validate(false, None).unwrap();

        for args in [
            &["--dump-corpus", "/tmp/corpus.jsonl"][..],
            &["--dump-shard-tokens", "4"],
            &["--dump-top-k", "16"],
        ] {
            let args = strings(args);
            let mut flags = DumpFlags::default();
            let mut i = 0;
            flags.parse_flag(&args, &mut i).unwrap();
            let error = flags.validate(true, None).unwrap_err();
            assert!(error.contains("requires --dump-dflash-features"), "{error}");
        }

        let mut flags = DumpFlags::default();
        let args = strings(&["--dump-dflash-features", "/tmp/out"]);
        flags.parse_flag(&args, &mut 0).unwrap();
        let error = flags.validate(false, None).unwrap_err();
        assert!(error.contains("requires --prompt, --prompt-file or --dump-corpus"), "{error}");

        let mut flags = DumpFlags::default();
        let args = strings(&["--dump-dflash-features", "/tmp/out", "--dump-corpus", "/tmp/c"]);
        flags.parse_flag(&args, &mut 0).unwrap();
        let mut i = 2;
        flags.parse_flag(&args, &mut i).unwrap();
        flags.validate(false, Some(Path::new("/tmp/prompt"))).unwrap_err();

        for (args, needle) in [
            (
                &["--dump-dflash-features", "/tmp/out", "--dump-shard-tokens", "0"][..],
                "--dump-shard-tokens must be at least 1",
            ),
            (
                &["--dump-dflash-features", "/tmp/out", "--dump-top-k", "202049"][..],
                "--dump-top-k must be between 0 and 202048",
            ),
            (
                &["--dump-dflash-features", "/tmp/out", "--dump-corpus", "/tmp/c"][..],
                "cannot be combined with --prompt",
            ),
        ] {
            let args = strings(args);
            let mut flags = DumpFlags::default();
            let mut i = 0;
            while i < args.len() {
                flags.parse_flag(&args, &mut i).unwrap();
                i += 1;
            }
            let error = flags.validate(true, None).unwrap_err();
            assert!(error.contains(needle), "{args:?}: {error}");
        }
    }

    #[test]
    fn non_muse_models_reject_dump_dflash_features() {
        let dir = std::env::temp_dir().join(format!("bare-dump-non-muse-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("config.json"), r#"{"model_type":"qwen3_5"}"#).unwrap();
        let args = strings(&[
            dir.to_str().unwrap(),
            "--dump-dflash-features",
            "/tmp/bare-dump-never",
            "--prompt",
            "hello",
        ]);
        let error = run_inference(&args).unwrap_err();
        assert_eq!(error, "--dump-dflash-features requires Muse Glimmer");
        std::fs::remove_dir_all(dir).unwrap();
    }
}

#[cfg(test)]
mod run_checkpoint_flag_tests {
    use super::*;

    #[test]
    fn run_help_succeeds_with_checkpoint_flags() {
        assert!(run_inference(&["--help".into()]).is_ok());
        assert!(RUN_USAGE.contains("[--save-checkpoint <tag>] [--restore-checkpoint <id:N|tag>]"));
        assert!(RUN_USAGE.contains("--save-checkpoint"));
        assert!(RUN_USAGE.contains("--restore-checkpoint"));
    }

    #[test]
    fn run_rejects_invalid_save_tag_and_restore_selector_before_loading_model() {
        let err = run_inference(&["--save-checkpoint".into(), "a/b".into()]).unwrap_err();
        assert!(err.contains("invalid checkpoint tag"), "{err}");
        let err = run_inference(&["--restore-checkpoint".into(), "id:0".into()]).unwrap_err();
        assert!(err.contains("checkpoint id must be >= 1"), "{err}");
    }

    #[test]
    fn run_rejects_checkpoint_flags_on_missing_value() {
        let err = run_inference(&["--save-checkpoint".into()]).unwrap_err();
        assert!(err.contains("missing value for --save-checkpoint"), "{err}");
        let err = run_inference(&["--restore-checkpoint".into()]).unwrap_err();
        assert!(err.contains("missing value for --restore-checkpoint"), "{err}");
    }

    #[test]
    fn help_reflects_fast_mode_and_bench_nll_flags() {
        assert!(BENCH_HELP.contains("--prompt-file"));
        assert!(BENCH_HELP.contains("--eval-nll"));
        assert!(!SERVE_HELP.contains("same precision"));
        assert!(!NEMOCHONK_HELP.contains("Tensor-core DSA indexer for faster long prompts"));
        assert!(!top_level_help().contains("same precision"));
        assert!(RUN_USAGE.contains("--draft-temp-scale <0.05..=2.0>"));
        assert!(BENCH_HELP.contains("--draft-temp-scale <0.05..=2.0>"));
        assert!(SERVE_HELP.contains("--draft-temp-scale <0.05..=2.0>"));
        assert!(top_level_help().contains("--draft-temp-scale <0.05..=2.0>"));
        assert!(NEMOCHONK_HELP.contains("--fp8-lm-head / --no-fp8-lm-head"));
        assert!(RUN_USAGE.contains("--fp8-lm-head | --no-fp8-lm-head"));
        assert!(BENCH_HELP.contains("--fp8-lm-head | --no-fp8-lm-head"));
        assert!(top_level_help().contains("--fp8-lm-head / --no-fp8-lm-head"));
    }

    #[test]
    fn draft_temp_scale_parses_valid_and_invalid_values() {
        for value in ["0.05", "0.85", "1.0", "2.0", "2"] {
            let args = ["--draft-temp-scale".to_owned(), value.to_owned()];
            let mut i = 0;
            let parsed = parse_draft_temp_scale_flag(&args, &mut i).unwrap();
            assert_eq!(parsed, value.parse::<f32>().unwrap(), "{value}");
            assert_eq!(i, 1);
        }
        for value in ["0.049", "2.01", "NaN", "nan", "inf", "-inf", "nope", ""] {
            let args = ["--draft-temp-scale".to_owned(), value.to_owned()];
            let mut i = 0;
            let error = parse_draft_temp_scale_flag(&args, &mut i).unwrap_err();
            assert!(
                error.contains("--draft-temp-scale must be a finite float in 0.05..=2.0"),
                "{value}: {error}"
            );
        }
        let missing = ["--draft-temp-scale".to_owned()];
        let mut i = 0;
        assert_eq!(
            parse_draft_temp_scale_flag(&missing, &mut i).unwrap_err(),
            "missing value for --draft-temp-scale"
        );
    }

    #[test]
    fn draft_temp_scale_is_accepted_by_run_bench_serve_and_chat() {
        let help = [
            "--draft-temp-scale".to_owned(),
            "0.85".to_owned(),
            "--help".to_owned(),
        ];
        assert!(run_inference(&help).is_ok());
        assert!(run_bench(&help).is_ok());
        assert!(run_serve(&help).is_ok());
        assert!(run_chat(&help).is_ok());

        let mut engine = EngineOptions::default();
        let args = ["--draft-temp-scale".to_owned(), "1.25".to_owned()];
        let mut i = 0;
        assert!(engine.parse_flag(&args, &mut i).unwrap());
        assert_eq!(engine.draft_temp_scale, Some(1.25));

        for command in [
            run_inference as fn(&[String]) -> Result<(), String>,
            run_bench,
            run_serve,
            run_chat,
        ] {
            let missing = ["--draft-temp-scale".to_owned()];
            assert!(
                command(&missing)
                    .unwrap_err()
                    .contains("missing value for --draft-temp-scale")
            );
            let bad = ["--draft-temp-scale".to_owned(), "NaN".to_owned()];
            assert!(command(&bad).unwrap_err().contains("0.05..=2.0"));
        }
    }
}
