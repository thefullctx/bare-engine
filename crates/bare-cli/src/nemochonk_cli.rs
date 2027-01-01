//! `bare run` / `bench` / `chat` / `serve` for NemoChonk (`params.json` hybrid GDP+DSA).
//!
//! Built against [`NemoChonkEngine`]: built-in MTP (`depth=3`) speculative decoding,
//! Tekken [`DraftShortlist`], L1 prefix reuse, and zero-reprefill `.bssd` v2 checkpoints.

use std::collections::VecDeque;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use bare_cuda::vmm::VmmSlabStats;
use bare_model::model_engine::BareModelEngine;
use bare_model::nemochonk_batch::{
    NemoChonkBatchError, NemoChonkMultiLaneEngine, NemoChonkMultiLaneOptions,
};
use bare_model::nemochonk_batch_sched::LaneSpecStep;
use bare_model::nemochonk_cache::NemoChonkPrefixSource;
use bare_model::exec_mode::{nemochonk_fast_ops, ExecMode};
use bare_model::nemochonk_cuda::{NemoChonkCudaOptions, EXACT_VERIFY_ROWS};
use bare_model::nemochonk_protocol::{
    chat_field, chat_list, chat_str, chat_value,
    render_nemochonk_prompt_tokens_reusing_system_prefix, NemoChonkControl,
};
use bare_model::prefix_cache::ssd_cache::{
    format::{CkptId, FormatError, GuaranteeTier},
    index::{ckpt_filename, IndexError},
    inspect_v2::inspect_v2_store,
    v2_store::{StoreError, V2Store, V2StoreConfig},
    SsdCacheConfig,
};
use bare_model::qwen4_protocol::ChatValue;
use bare_model::sampling::Rng;
use bare_model::structured::{Constraints, Schema, StructuredEvent, StructuredSampler, TokenVocabulary};
use bare_model::{
    dumps_python, reject_multimodal_inputs, render_nemochonk_prompt_tokens, sampling_defaults,
    DraftShortlist, NemoChonkChatMessage, NemoChonkChatOptions, NemoChonkCoDrafterConfig,
    NemoChonkCoDrafterStats, NemoChonkConfig, NemoChonkEngine,
    NemoChonkEngineOptions, NemoChonkMtpStats, NemoChonkReasoningEffort, NemoChonkStreamEvent,
    NemoChonkStreamParser, NemoChonkToolCall, SamplingParams, TekkenStreamDecoder, TekkenTokenizer,
};
use bare_server::checkpoints::{
    validate_checkpoint_tag, CheckpointError, CheckpointSelectorDto, CheckpointSummaryDto,
    CheckpointTierDto, RestoreCheckpointRequest, RestoreCheckpointResponse, SaveCheckpointRequest,
    SaveCheckpointResponse, VerifyCheckpointResponse,
};
use bare_server::{
    serve_http_with_config, GenerateParams, GenerateStats, InferenceBackend, RequestValidator, ResponseFormat,
    SamplingDefaults, ServeConfig, StreamEvent, WireChat,
};
use serde_json::Value;

use crate::qwen35_cli::StopText;

#[path = "nemochonk_multilane.rs"]
pub(crate) mod multilane;

const DEFAULT_MAX_SEQ_LEN: usize = 32_768;
const DEFAULT_L1_BYTES: usize = 512 * 1024 * 1024;
/// Tekken draft shortlist for the published 95B vocabulary.
pub const DEFAULT_NEMOCHONK_SHORTLIST: usize = 65_536;
/// Vocabularies at or below this size draft from the full LM head.
pub const NEMOCHONK_SHORTLIST_VOCAB_GATE: usize = 32_768;
/// Built-in MTP depth on NemoChonk-Nano-95B-A7B.
pub const NEMOCHONK_MTP_DEPTH: usize = 3;
pub(crate) const TEXT_ONLY_REJECT: &str =
    "NemoChonk vision/image inputs are not supported in BARE text-only v1";

/// Shortlist cap for MTP drafts. `None` means the drafter scans the full head.
pub fn nemochonk_shortlist_cap(
    vocab_size: usize,
    shortlist_len: Option<usize>,
    no_shortlist: bool,
    full_mtp_head: bool,
) -> Option<usize> {
    if no_shortlist || full_mtp_head || vocab_size <= NEMOCHONK_SHORTLIST_VOCAB_GATE {
        return None;
    }
    let cap = shortlist_len.unwrap_or(DEFAULT_NEMOCHONK_SHORTLIST);
    if cap == 0 || cap >= vocab_size {
        None
    } else {
        Some(cap)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MtpDraftHeadMode {
    FullBf16,
    ShortlistBf16(usize),
    FullQ4,
}

fn full_mtp_head_from_env() -> bool {
    std::env::var("BARE_NEMOCHONK_FULL_MTP_HEAD").ok().as_deref() == Some("1")
}

fn q4_mtp_head_from_env() -> bool {
    std::env::var("BARE_NEMOCHONK_Q4_MTP_HEAD").ok().as_deref() != Some("0")
}

pub fn nemochonk_mtp_head_mode(
    vocab_size: usize,
    shortlist_len: Option<usize>,
    no_shortlist: bool,
    full_mtp_head: bool,
    q4_mtp_head: bool,
) -> MtpDraftHeadMode {
    if no_shortlist || full_mtp_head || vocab_size <= NEMOCHONK_SHORTLIST_VOCAB_GATE {
        return MtpDraftHeadMode::FullBf16;
    }
    if let Some(cap) = shortlist_len {
        return match nemochonk_shortlist_cap(vocab_size, Some(cap), false, false) {
            Some(cap) => MtpDraftHeadMode::ShortlistBf16(cap),
            None => MtpDraftHeadMode::FullBf16,
        };
    }
    if q4_mtp_head {
        return MtpDraftHeadMode::FullQ4;
    }
    match nemochonk_shortlist_cap(vocab_size, None, false, false) {
        Some(cap) => MtpDraftHeadMode::ShortlistBf16(cap),
        None => MtpDraftHeadMode::FullBf16,
    }
}

/// Drafting totals of every drafter, for one request or several.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct SpecStats {
    mtp: NemoChonkMtpStats,
    dflash2: NemoChonkMtpStats,
    codrafter: NemoChonkCoDrafterStats,
}

impl SpecStats {
    fn read(engine: &NemoChonkEngine) -> Self {
        Self {
            mtp: engine.mtp_stats(),
            dflash2: engine.dflash2_stats(),
            codrafter: engine.codrafter_stats(),
        }
    }

    fn zip(self, other: Self, f: impl Fn(u64, u64) -> u64) -> Self {
        let rounds = |a: NemoChonkMtpStats, b: NemoChonkMtpStats| NemoChonkMtpStats {
            drafted_tokens: f(a.drafted_tokens, b.drafted_tokens),
            accepted_tokens: f(a.accepted_tokens, b.accepted_tokens),
            rounds: f(a.rounds, b.rounds),
        };
        Self {
            mtp: rounds(self.mtp, other.mtp),
            dflash2: rounds(self.dflash2, other.dflash2),
            codrafter: NemoChonkCoDrafterStats {
                queries: f(self.codrafter.queries, other.codrafter.queries),
                hits: f(self.codrafter.hits, other.codrafter.hits),
                drafted_tokens: f(self.codrafter.drafted_tokens, other.codrafter.drafted_tokens),
                accepted_tokens: f(self.codrafter.accepted_tokens, other.codrafter.accepted_tokens),
            },
        }
    }

    fn since(self, before: Self) -> Self {
        self.zip(before, u64::saturating_sub)
    }

    fn plus(self, other: Self) -> Self {
        self.zip(other, u64::saturating_add)
    }

    /// All drafters together. A co-drafter hit is one round.
    fn total(self) -> NemoChonkMtpStats {
        let (m, d, c) = (self.mtp, self.dflash2, self.codrafter);
        NemoChonkMtpStats {
            drafted_tokens: m.drafted_tokens + d.drafted_tokens + c.drafted_tokens,
            accepted_tokens: m.accepted_tokens + d.accepted_tokens + c.accepted_tokens,
            rounds: m.rounds + d.rounds + c.hits,
        }
    }
}

pub(crate) fn accept_rate_pct(stats: NemoChonkMtpStats) -> f64 {
    if stats.drafted_tokens == 0 {
        return 0.0;
    }
    100.0 * stats.accepted_tokens as f64 / stats.drafted_tokens as f64
}

fn format_mtp_stats(stats: NemoChonkMtpStats) -> String {
    format!(
        "drafted {} accepted {} rounds {} mean accepted/round {:.2}",
        stats.drafted_tokens,
        stats.accepted_tokens,
        stats.rounds,
        stats.mean_accepted_per_round()
    )
}

/// Operations that run a reordered kernel in `mode`. BARE EXACT has none, so there an FP8 LM head
/// shows only as `fp8_lm_head` in the benchmark JSON.
fn reordered_ops(mode: ExecMode, fp8_lm_head: bool) -> &'static [&'static str] {
    match mode {
        ExecMode::Exact => &[],
        ExecMode::Fast => nemochonk_fast_ops(fp8_lm_head),
    }
}

/// `dense=` value of the execution label.
fn dense_label(fp8_trunk: bool, fp8_gdp: bool) -> &'static str {
    match (fp8_trunk, fp8_gdp) {
        (false, false) => "bf16",
        (true, false) => "fp8-trunk",
        (false, true) => "fp8-gdp",
        (true, true) => "fp8-trunk+fp8-gdp",
    }
}

/// The `X-Bare-Execution` value.
fn execution_label(mode: ExecMode, fp8_trunk: bool, fp8_gdp: bool, fp8_lm_head: bool) -> String {
    let ops = reordered_ops(mode, fp8_lm_head);
    mode.execution_label_with_ops(dense_label(fp8_trunk, fp8_gdp), ops)
}

/// Execution mode, precision and drafters the engine was loaded with.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct ActiveModes {
    exec_mode: ExecMode,
    fp8_trunk: bool,
    fp8_gdp: bool,
    fp8_lm_head: bool,
    codrafter: bool,
    mtp: bool,
    dflash2: bool,
}

impl ActiveModes {
    fn drafter_kind(self) -> &'static str {
        match (self.dflash2, self.mtp) {
            (true, _) => "dflash2",
            (false, true) => "mtp",
            (false, false) => "none",
        }
    }

    fn drafts(self) -> bool {
        self.dflash2 || self.mtp || self.codrafter
    }

    /// Name for the benchmark report.
    fn drafter_label(self) -> Option<&'static str> {
        match (self.drafter_kind(), self.codrafter) {
            ("dflash2", false) => Some("DFlash2"),
            ("dflash2", true) => Some("Suffix+DFlash2"),
            ("mtp", false) => Some("MTP-3"),
            ("mtp", true) => Some("Suffix+MTP-3"),
            (_, true) => Some("Suffix"),
            _ => None,
        }
    }

    fn weights_label(self) -> &'static str {
        match (self.fp8_trunk, self.fp8_gdp) {
            (false, false) => "MXFP4+BF16",
            (true, false) => "MXFP4+FP8",
            (false, true) => "MXFP4+BF16+FP8-GDP",
            (true, true) => "MXFP4+FP8+FP8-GDP",
        }
    }

    fn execution_label(self) -> String {
        execution_label(self.exec_mode, self.fp8_trunk, self.fp8_gdp, self.fp8_lm_head)
    }

    /// `execution` object of the `bare bench` JSON.
    fn execution_json(self) -> Value {
        serde_json::json!({
            "mode": self.exec_mode.as_str(),
            "dense": dense_label(self.fp8_trunk, self.fp8_gdp),
            "reordered_ops": reordered_ops(self.exec_mode, self.fp8_lm_head),
            "label": self.execution_label(),
        })
    }

    /// The fields that `bare bench` JSON and the stderr summary share.
    fn stats_json(self, stats: SpecStats) -> serde_json::Map<String, Value> {
        let fields = serde_json::json!({
            "fp8_trunk": self.fp8_trunk,
            "fp8_gdp": self.fp8_gdp,
            "fp8_lm_head": self.fp8_lm_head,
            "codrafter": self.codrafter,
            "drafter_kind": self.drafter_kind(),
            "dflash2_mean_accepted": stats.dflash2.mean_accepted_per_round(),
            "codrafter_hits": stats.codrafter.hits,
            "codrafter_accepted": stats.codrafter.accepted_tokens,
        });
        match fields {
            Value::Object(map) => map,
            _ => unreachable!("json! built an object"),
        }
    }

    fn summary(self, stats: SpecStats) -> String {
        format!(
            "nemochonk stats: fp8_trunk={} fp8_gdp={} fp8_lm_head={} codrafter={} \
             drafter_kind={} dflash2_mean_accepted={:.2} codrafter_hits={} codrafter_accepted={}",
            self.fp8_trunk,
            self.fp8_gdp,
            self.fp8_lm_head,
            self.codrafter,
            self.drafter_kind(),
            stats.dflash2.mean_accepted_per_round(),
            stats.codrafter.hits,
            stats.codrafter.accepted_tokens,
        )
    }
}

/// Rank the first-step FP32 logits and keep the top `k` `(token_id, logit)` pairs.
pub fn top_k_logits(logits: &[f32], vocab: usize, k: usize) -> Vec<(u32, f32)> {
    let n = vocab.min(logits.len());
    let mut ranked: Vec<(u32, f32)> = logits
        .iter()
        .take(n)
        .enumerate()
        .map(|(i, &v)| (i as u32, v))
        .collect();
    ranked.sort_by(|a, b| {
        b.1.partial_cmp(&a.1)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then(a.0.cmp(&b.0))
    });
    ranked.truncate(k);
    ranked
}

fn dump_first_step_logits(logits: &[f32], vocab: usize) -> Result<(), String> {
    let Some(path) = std::env::var_os("BARE_NEMOCHONK_DUMP_LOGITS") else {
        return Ok(());
    };
    let top = top_k_logits(logits, vocab, 20);
    let body = serde_json::json!({
        "top20": top.iter().map(|(id, logit)| serde_json::json!({"id": id, "logit": logit})).collect::<Vec<_>>(),
    });
    std::fs::write(&path, serde_json::to_vec_pretty(&body).map_err(|e| e.to_string())?)
        .map_err(|e| format!("{}: {e}", Path::new(&path).display()))
}

/// Most tokens a DFlash-2 round can draft: the 16-token block without its anchor.
const MAX_DFLASH2_STEPS: usize = 15;
const DFLASH2_DIR_ENV: &str = "BARE_DFLASH2_DIR";
const DFLASH2_STEPS_ENV: &str = "BARE_NEMOCHONK_DFLASH_K";
const CODRAFTER_MIN_MATCH_ENV: &str = "BARE_NEMOCHONK_CODRAFTER_MIN_MATCH";
const CODRAFTER_MIN_DRAFT_ENV: &str = "BARE_NEMOCHONK_CODRAFTER_MIN_DRAFT";
const CODRAFTER_ADAPTIVE_ENV: &str = "BARE_NEMOCHONK_CODRAFTER_ADAPTIVE";
const CODRAFTER_MIN_MATCH_RANGE: std::ops::RangeInclusive<usize> = 2..=16;
const CODRAFTER_MIN_DRAFT_RANGE: std::ops::RangeInclusive<usize> = 1..=7;

fn env_value(env: &impl Fn(&str) -> Option<String>, name: &str) -> Option<String> {
    env(name).filter(|value| !value.trim().is_empty())
}

fn parse_codrafter_usize(
    name: &str,
    raw: &str,
    range: std::ops::RangeInclusive<usize>,
) -> Result<usize, String> {
    match raw.trim().parse::<usize>() {
        Ok(value) if range.contains(&value) => Ok(value),
        _ => Err(format!(
            "{name} must be {}..={}, got {raw:?}",
            range.start(),
            range.end()
        )),
    }
}

fn parse_codrafter_adaptive(raw: &str) -> Result<bool, String> {
    match raw.trim() {
        "0" | "false" => Ok(false),
        "1" | "true" => Ok(true),
        _ => Err(format!(
            "{CODRAFTER_ADAPTIVE_ENV} must be 0, 1, true, or false, got {raw:?}"
        )),
    }
}

/// EXACT promises the bits of plain decoding, which longer rounds than [`EXACT_VERIFY_ROWS`] do not
/// keep. `steps` leaves out the anchor, and `None` is the engine's default, which is exact.
fn check_exact_drafts(mode: ExecMode, steps: Option<usize>) -> Result<(), String> {
    const MOST: usize = EXACT_VERIFY_ROWS - 1;
    match steps {
        Some(steps) if mode == ExecMode::Exact && steps > MOST => Err(format!(
            "NemoChonk --drafter dflash2 with {steps} draft steps is not bit-exact; \
             use --mode fast, or at most {MOST} (--draft-steps or {DFLASH2_STEPS_ENV})"
        )),
        _ => Ok(()),
    }
}

/// `--codrafter` starts from serving defaults, then optional env overrides.
fn nemochonk_codrafter_config(
    enabled: bool,
    env: impl Fn(&str) -> Option<String>,
) -> Result<Option<NemoChonkCoDrafterConfig>, String> {
    if !enabled {
        return Ok(None);
    }
    let mut config = NemoChonkCoDrafterConfig::serve_default();
    if let Some(raw) = env_value(&env, CODRAFTER_MIN_MATCH_ENV) {
        config.min_match_len =
            parse_codrafter_usize(CODRAFTER_MIN_MATCH_ENV, &raw, CODRAFTER_MIN_MATCH_RANGE)?;
    }
    if let Some(raw) = env_value(&env, CODRAFTER_MIN_DRAFT_ENV) {
        config.min_draft_len =
            parse_codrafter_usize(CODRAFTER_MIN_DRAFT_ENV, &raw, CODRAFTER_MIN_DRAFT_RANGE)?;
    }
    if let Some(raw) = env_value(&env, CODRAFTER_ADAPTIVE_ENV) {
        config.adaptive_backoff = parse_codrafter_adaptive(&raw)?;
    }
    Ok(Some(config))
}

/// Flags of `run`, `bench`, `serve` and `chat` that only NemoChonk has.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct NemoChonkFlags {
    pub fp8_gdp: bool,
    pub fp8_lm_head: Option<bool>,
    pub drafter_dir: Option<PathBuf>,
}

impl NemoChonkFlags {
    pub fn parse_flag(&mut self, args: &[String], i: &mut usize) -> Result<bool, String> {
        match args[*i].as_str() {
            "--fp8-gdp" => self.fp8_gdp = true,
            "--fp8-lm-head" => self.fp8_lm_head = Some(true),
            "--no-fp8-lm-head" => self.fp8_lm_head = Some(false),
            "--drafter-dir" => {
                self.drafter_dir = Some(crate::parse_str_flag(args, i, "--drafter-dir")?.into());
            }
            _ => return Ok(false),
        }
        Ok(true)
    }

    pub fn check_model(&self, nemochonk: bool) -> Result<(), String> {
        if !nemochonk && self.fp8_gdp {
            return Err("--fp8-gdp requires NemoChonk".into());
        }
        if !nemochonk {
            match self.fp8_lm_head {
                Some(true) => return Err("--fp8-lm-head requires NemoChonk".into()),
                Some(false) => return Err("--no-fp8-lm-head requires NemoChonk".into()),
                None => {}
            }
        }
        if !nemochonk && self.drafter_dir.is_some() {
            return Err("--drafter-dir requires NemoChonk".into());
        }
        Ok(())
    }
}

/// Resolve NemoChonk FP8 LM head: explicit flag, then `BARE_NEMOCHONK_FP8_LM_HEAD`,
/// then auto-on in FAST with `--fp8-trunk`, else off.
pub fn resolve_fp8_lm_head(
    flag: Option<bool>,
    exec_mode: ExecMode,
    fp8_trunk: bool,
    env: Option<&str>,
) -> bool {
    if let Some(value) = flag {
        return value;
    }
    match env.map(str::trim) {
        Some("1") => true,
        Some("0") => false,
        _ => exec_mode == ExecMode::Fast && fp8_trunk,
    }
}

/// Execution mode, precision and drafters to load, resolved from the flags and the environment.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct NemoChonkModes {
    pub exec_mode: ExecMode,
    pub fp8_trunk: bool,
    pub fp8_gdp: bool,
    pub fp8_lm_head: bool,
    pub use_mtp: bool,
    pub codrafter: bool,
    pub dflash2_dir: Option<PathBuf>,
    /// Drafted tokens per DFlash-2 round, without the anchor. `None` is the engine's default.
    pub dflash2_steps: Option<usize>,
}

impl NemoChonkModes {
    /// The mode stays EXACT; the caller sets it. `draft_steps` is `None` for `auto`. `env` reads the environment.
    pub(crate) fn resolve(
        flags: &NemoChonkFlags,
        choice: &crate::DrafterChoice,
        no_mtp: bool,
        fp8_trunk: bool,
        codrafter: bool,
        draft_steps: Option<usize>,
        env: impl Fn(&str) -> Option<String>,
    ) -> Result<Self, String> {
        let use_mtp = crate::nemochonk_mtp(choice, false)? && !no_mtp;
        let env = |name: &str| env(name).filter(|value| !value.trim().is_empty());
        let dflash2_dir = match choice {
            crate::DrafterChoice::Dflash2(None) => Some(
                flags
                    .drafter_dir
                    .clone()
                    .or_else(|| env(DFLASH2_DIR_ENV).map(PathBuf::from))
                    .ok_or_else(|| {
                        format!(
                            "NemoChonk --drafter dflash2 needs --drafter-dir <path> or {DFLASH2_DIR_ENV}"
                        )
                    })?,
            ),
            _ if flags.drafter_dir.is_some() => {
                return Err("--drafter-dir requires --drafter dflash2".into());
            }
            crate::DrafterChoice::Dflash2(Some(path)) if !crate::is_builtin_drafter(path) => {
                Some(path.clone())
            }
            _ => None,
        };
        if let Some(dir) = &dflash2_dir {
            crate::resolve_dflash2_dir(Some(dir))?;
        }
        let dflash2_steps = match (&dflash2_dir, draft_steps) {
            (Some(_), Some(steps)) => Some(steps),
            (Some(_), None) => env(DFLASH2_STEPS_ENV)
                .map(|raw| match raw.trim().parse::<usize>() {
                    Ok(k) if (1..=MAX_DFLASH2_STEPS).contains(&k) => Ok(k),
                    _ => Err(format!(
                        "{DFLASH2_STEPS_ENV} must be 1..={MAX_DFLASH2_STEPS}, got {raw:?}"
                    )),
                })
                .transpose()?,
            (None, Some(steps)) if steps > 7 => {
                return Err(format!("--draft-steps {steps} requires --drafter dflash2 on NemoChonk"));
            }
            (None, _) => None,
        };
        let fp8_lm_head_env = env("BARE_NEMOCHONK_FP8_LM_HEAD");
        Ok(Self {
            exec_mode: ExecMode::default(),
            fp8_trunk,
            fp8_gdp: flags.fp8_gdp,
            // Caller re-resolves with the real exec_mode; see `nemochonk_modes`.
            fp8_lm_head: resolve_fp8_lm_head(
                flags.fp8_lm_head,
                ExecMode::default(),
                fp8_trunk,
                fp8_lm_head_env.as_deref(),
            ),
            use_mtp,
            codrafter,
            dflash2_dir,
            dflash2_steps,
        })
    }

    /// The `X-Bare-Execution` value.
    pub fn execution_label(&self) -> String {
        execution_label(self.exec_mode, self.fp8_trunk, self.fp8_gdp, self.fp8_lm_head)
    }
}

/// `bare chat` builds its options with [`NemoChonkCliOptions::from_vmm_env`] and knows only some
/// of the modes, so `run_chat` leaves all of them here first.
static CHAT_MODES: OnceLock<NemoChonkModes> = OnceLock::new();

pub fn set_chat_modes(modes: NemoChonkModes) -> Result<(), String> {
    check_exact_drafts(modes.exec_mode, modes.dflash2_steps)?;
    CHAT_MODES
        .set(modes)
        .map_err(|_| "NemoChonk chat modes are already set".into())
}

#[derive(Clone, Debug)]
pub struct NemoChonkCliOptions {
    pub max_seq_len: Option<usize>,
    pub max_mem_gb: Option<f64>,
    pub use_vmm_kv: bool,
    pub vmm_shrink: bool,
    pub exec_mode: ExecMode,
    pub fp8_trunk: bool,
    pub fp8_gdp: bool,
    pub fp8_lm_head: bool,
    pub use_mtp: bool,
    pub codrafter: bool,
    pub dflash2_dir: Option<PathBuf>,
    pub dflash2_steps: Option<usize>,
    pub prefix_slots: Option<usize>,
    pub ssd_cache: Option<SsdCacheConfig>,
    pub reasoning_effort: NemoChonkReasoningEffort,
    pub system: Option<String>,
    pub json_schema: Option<String>,
    pub warmup: usize,
    pub iters: usize,
    pub shortlist_len: Option<usize>,
    pub no_shortlist: bool,
    pub eval_nll: bool,
}

impl Default for NemoChonkCliOptions {
    fn default() -> Self {
        Self {
            max_seq_len: None,
            max_mem_gb: None,
            use_vmm_kv: true,
            vmm_shrink: false,
            exec_mode: ExecMode::default(),
            fp8_trunk: false,
            fp8_gdp: false,
            fp8_lm_head: false,
            use_mtp: true,
            codrafter: false,
            dflash2_dir: None,
            dflash2_steps: None,
            prefix_slots: None,
            ssd_cache: None,
            reasoning_effort: NemoChonkReasoningEffort::High,
            system: None,
            json_schema: None,
            warmup: 0,
            iters: 1,
            shortlist_len: None,
            no_shortlist: false,
            eval_nll: false,
        }
    }
}

impl NemoChonkCliOptions {
    pub fn from_vmm_env() -> Self {
        let mut opts = Self {
            use_vmm_kv: !bare_cuda::vmm::vmm_disabled_by_env(),
            vmm_shrink: bare_cuda::vmm::vmm_shrink_enabled_by_env(),
            ..Self::default()
        };
        if let Some(modes) = CHAT_MODES.get() {
            opts.set_modes(modes.clone());
        }
        opts
    }

    pub fn set_modes(&mut self, modes: NemoChonkModes) {
        self.exec_mode = modes.exec_mode;
        self.fp8_trunk = modes.fp8_trunk;
        self.fp8_gdp = modes.fp8_gdp;
        self.fp8_lm_head = modes.fp8_lm_head;
        self.use_mtp = modes.use_mtp;
        self.codrafter = modes.codrafter;
        self.dflash2_dir = modes.dflash2_dir;
        self.dflash2_steps = modes.dflash2_steps;
    }

    fn engine_options(&self, max_seq_len: usize) -> Result<NemoChonkEngineOptions, String> {
        self.engine_options_with_env(max_seq_len, |name| std::env::var(name).ok())
    }

    fn engine_options_with_env(
        &self,
        max_seq_len: usize,
        env: impl Fn(&str) -> Option<String>,
    ) -> Result<NemoChonkEngineOptions, String> {
        check_exact_drafts(self.exec_mode, self.dflash2_steps)?;
        Ok(NemoChonkEngineOptions {
            cuda: NemoChonkCudaOptions {
                max_seq_len,
                use_vmm_kv: self.use_vmm_kv,
                vmm_shrink: self.vmm_shrink,
                use_cuda_graph: true,
                max_mem_gb: self.max_mem_gb,
                fp8_trunk: self.fp8_trunk,
                fp8_gdp: self.fp8_gdp,
                fp8_lm_head: self.fp8_lm_head,
                fast_indexer: self.exec_mode == ExecMode::Fast,
                fast_prefill: self.exec_mode == ExecMode::Fast,
                ..NemoChonkCudaOptions::default()
            },
            load_mtp: self.use_mtp,
            draft_depth: self.use_mtp.then_some(NEMOCHONK_MTP_DEPTH),
            prefix_cache_bytes: l1_bytes(self.prefix_slots),
            prefix_store: None,
            codrafter: nemochonk_codrafter_config(self.codrafter, env)?,
            dflash2_dir: self.dflash2_dir.clone(),
            // The block counts the anchor.
            dflash2_active_block_size: self.dflash2_steps.map(|steps| steps + 1),
        })
    }
}

pub struct RunRequest<'a> {
    pub prompt: &'a str,
    pub raw: bool,
    pub max_tokens: usize,
    pub sampling: &'a SamplingParams,
}

struct Loaded {
    engine: NemoChonkEngine,
    tokenizer: TekkenTokenizer,
    load_ms: f64,
    opts: NemoChonkCliOptions,
    /// For structured output. Made for the first request that needs it.
    vocabulary: Option<TokenVocabulary>,
}

/// The vocabulary in `slot`, which `build` fills if it is empty.
fn cached_vocabulary(
    slot: &mut Option<TokenVocabulary>,
    build: impl FnOnce() -> Result<TokenVocabulary, String>,
) -> Result<&TokenVocabulary, String> {
    if slot.is_none() {
        *slot = Some(build()?);
    }
    slot.as_ref().ok_or_else(|| "no token vocabulary".into())
}

impl Loaded {
    fn load(dir: &Path, opts: &NemoChonkCliOptions) -> Result<Self, String> {
        Self::load_with_store(dir, opts, None)
    }

    /// [`Self::load`] with an SSD store behind the prefix cache.
    fn load_with_store(
        dir: &Path,
        opts: &NemoChonkCliOptions,
        store: Option<V2Store>,
    ) -> Result<Self, String> {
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
        let mut engine_options = opts.engine_options(max_seq_len)?;
        engine_options.prefix_store = store;
        let mut engine = NemoChonkEngine::load(dir, engine_options)?;
        attach_shortlist(&mut engine, dir, opts)?;
        Ok(Self {
            engine,
            tokenizer,
            load_ms: t0.elapsed().as_secs_f64() * 1000.0,
            opts: opts.clone(),
            vocabulary: None,
        })
    }

    fn modes(&self) -> ActiveModes {
        ActiveModes {
            exec_mode: if self.engine.fast_indexer() {
                ExecMode::Fast
            } else {
                ExecMode::Exact
            },
            fp8_trunk: self.engine.fp8_trunk(),
            fp8_gdp: self.engine.fp8_gdp(),
            fp8_lm_head: self.engine.fp8_lm_head(),
            codrafter: self.opts.codrafter,
            mtp: self.engine.has_mtp(),
            dflash2: self.engine.has_dflash2(),
        }
    }

    fn reset(&mut self) -> Result<(), String> {
        self.engine.reset_caches()
    }
}

fn l1_bytes(prefix_slots: Option<usize>) -> usize {
    match prefix_slots {
        Some(0) => 0,
        Some(n) => DEFAULT_L1_BYTES.saturating_mul(n.max(1)),
        None => DEFAULT_L1_BYTES,
    }
}

fn attach_shortlist(
    engine: &mut NemoChonkEngine,
    dir: &Path,
    opts: &NemoChonkCliOptions,
) -> Result<(), String> {
    if !engine.has_mtp() {
        return Ok(());
    }
    match nemochonk_mtp_head_mode(
        engine.vocab_size(),
        opts.shortlist_len,
        opts.no_shortlist,
        full_mtp_head_from_env(),
        q4_mtp_head_from_env(),
    ) {
        MtpDraftHeadMode::FullBf16 => {
            engine.set_shortlist(None)?;
            engine.set_q4_draft_head(false)?;
            Ok(())
        }
        MtpDraftHeadMode::ShortlistBf16(cap) => {
            let shortlist = DraftShortlist::for_nemochonk(dir, cap)?;
            engine.set_shortlist(Some(shortlist.token_ids()))
        }
        MtpDraftHeadMode::FullQ4 => engine.set_q4_draft_head(true),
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
/// Without an explicit flag, and for `"high"` (which parses as `0.9`), this is NemoChonk's own
/// default of `0.7`. Both values select `"high"`.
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
            // Same cutoff as `GenerateParams::nemochonk_reasoning_effort`: `"high"` is 0.9.
            Ok(v) if v <= 0.92 => Ok(NemoChonkReasoningEffort::High),
            Ok(_) => Ok(NemoChonkReasoningEffort::Max),
            Err(_) => Err(format!(
                "--reasoning-effort must be none|low|high|max or a number, got {raw:?}"
            )),
        },
    }
}

pub(crate) fn sampling_from_params(params: &GenerateParams) -> SamplingParams {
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

pub(crate) fn apply_serve_sampling_defaults(defaults: &mut SamplingDefaults) {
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

pub(crate) fn effort_from_params(params: &GenerateParams) -> NemoChonkReasoningEffort {
    match params.nemochonk_reasoning_effort() {
        "none" => NemoChonkReasoningEffort::None,
        "low" => NemoChonkReasoningEffort::Low,
        "max" => NemoChonkReasoningEffort::Max,
        _ => NemoChonkReasoningEffort::High,
    }
}

/// Structured JSON may open `[THINK]` only on a chat request that still allows reasoning.
pub(crate) fn structured_allow_thinking(
    is_chat: bool,
    effort: NemoChonkReasoningEffort,
) -> bool {
    is_chat && effort != NemoChonkReasoningEffort::None
}

fn field_str<'a>(value: &'a ChatValue, key: &str) -> Option<&'a str> {
    chat_field(value, key).and_then(chat_str)
}

fn field_text(value: &ChatValue, key: &str) -> Result<String, String> {
    chat_field(value, key).map_or_else(|| Ok(String::new()), content_text)
}

fn content_text(content: &ChatValue) -> Result<String, String> {
    match content {
        ChatValue::Null => Ok(String::new()),
        ChatValue::String(s) => Ok(s.clone()),
        ChatValue::Array(parts) => {
            let mut out = String::new();
            for part in parts {
                if part_is_image(part) {
                    return Err(TEXT_ONLY_REJECT.into());
                }
                if let Some(text) = field_str(part, "text").or_else(|| chat_str(part)) {
                    out.push_str(text);
                }
            }
            Ok(out)
        }
        other => Ok(dumps_python(other)),
    }
}

fn part_is_image(part: &ChatValue) -> bool {
    matches!(
        field_str(part, "type").unwrap_or(""),
        "image" | "image_url" | "input_image" | "image_file" | "video" | "input_video"
    ) || chat_field(part, "image_url").is_some()
        || chat_field(part, "image").is_some()
}

fn reject_message_images(messages: &[ChatValue]) -> Result<(), String> {
    for message in messages {
        let parts = chat_field(message, "content").and_then(chat_list);
        if parts.is_some_and(|parts| parts.iter().any(part_is_image))
            || chat_field(message, "image_url").is_some()
            || chat_field(message, "images").is_some()
        {
            return Err(TEXT_ONLY_REJECT.into());
        }
    }
    Ok(())
}

/// OpenAI clients send the arguments as JSON text, whose key order is the model's own.
fn parse_tool_arguments(value: &ChatValue) -> ChatValue {
    let parsed = chat_str(value).and_then(|text| serde_json::from_str(text).ok());
    parsed.unwrap_or_else(|| value.clone())
}

fn assistant_tool_calls(message: &ChatValue) -> Vec<NemoChonkToolCall> {
    let mut calls = Vec::new();
    let mut add = |call: &ChatValue, function: &ChatValue, arguments: Option<ChatValue>| {
        calls.push(NemoChonkToolCall {
            name: field_str(function, "name").unwrap_or("").to_string(),
            arguments: arguments.unwrap_or(ChatValue::Null),
            call_id: field_str(call, "id").map(str::to_string),
        });
    };
    for item in chat_field(message, "tool_calls").and_then(chat_list).unwrap_or_default() {
        let function = chat_field(item, "function").unwrap_or(item);
        let arguments = chat_field(function, "arguments").map(parse_tool_arguments);
        add(item, function, arguments);
    }
    for part in chat_field(message, "content").and_then(chat_list).unwrap_or_default() {
        if field_str(part, "type") == Some("tool_use") {
            add(part, part, chat_field(part, "input").cloned());
        }
    }
    calls
}

/// Convert OpenAI / Anthropic wire messages into NemoChonk chat turns.
pub fn chat_messages_from_wire(messages: &[ChatValue]) -> Result<Vec<NemoChonkChatMessage>, String> {
    reject_message_images(messages)?;
    let mut out = Vec::new();
    for message in messages {
        let parts = chat_field(message, "content").and_then(chat_list);
        match field_str(message, "role").unwrap_or("user") {
            "system" | "developer" => {
                out.push(NemoChonkChatMessage::System(field_text(message, "content")?));
            }
            "user" => {
                let Some(parts) = parts else {
                    out.push(NemoChonkChatMessage::User(field_text(message, "content")?));
                    continue;
                };
                let mut text = String::new();
                for part in parts {
                    if field_str(part, "type") == Some("tool_result") {
                        out.push(NemoChonkChatMessage::Tool {
                            content: field_text(part, "content")?,
                            call_id: field_str(part, "tool_use_id").map(str::to_string),
                        });
                    } else if let Some(t) = field_str(part, "text") {
                        text.push_str(t);
                    }
                }
                if !text.is_empty() || parts.is_empty() {
                    out.push(NemoChonkChatMessage::User(text));
                }
            }
            "assistant" => {
                let reasoning = chat_field(message, "reasoning")
                    .or_else(|| chat_field(message, "reasoning_content"))
                    .and_then(chat_str)
                    .map(str::to_string);
                let content = match parts {
                    Some(parts) => parts
                        .iter()
                        .filter(|p| !matches!(field_str(p, "type"), Some("thinking" | "reasoning")))
                        .filter_map(|p| field_str(p, "text"))
                        .collect(),
                    None => field_text(message, "content")?,
                };
                out.push(NemoChonkChatMessage::Assistant {
                    content,
                    reasoning,
                    tool_calls: assistant_tool_calls(message),
                });
            }
            "tool" => {
                out.push(NemoChonkChatMessage::Tool {
                    content: field_text(message, "content")?,
                    call_id: field_str(message, "tool_call_id").map(str::to_string),
                });
            }
            other => return Err(format!("unsupported chat role {other:?}")),
        }
    }
    Ok(out)
}

/// Which tools a request lets the model call.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ToolChoice<'a> {
    Auto,
    None,
    Named(&'a str),
}

impl<'a> ToolChoice<'a> {
    fn parse(choice: Option<&'a Value>) -> Result<Self, String> {
        let choice = match choice {
            None | Some(Value::Null) => return Ok(Self::Auto),
            Some(choice) => choice,
        };
        let kind = choice.as_str().or_else(|| choice["type"].as_str());
        match kind {
            Some("auto") => Ok(Self::Auto),
            Some("none") => Ok(Self::None),
            Some("required" | "any") => Err(
                "NemoChonk cannot force a tool call: use tool_choice \"auto\", \"none\" or a named tool"
                    .into(),
            ),
            Some("function" | "tool") if choice.is_object() => choice["function"]["name"]
                .as_str()
                .or_else(|| choice["name"].as_str())
                .map(Self::Named)
                .ok_or_else(|| "tool_choice names no tool".into()),
            _ => Err(format!("unsupported tool_choice {choice}")),
        }
    }

    /// The tools that the prompt shows.
    fn select(self, tools: Option<Vec<ChatValue>>) -> Result<Option<Vec<ChatValue>>, String> {
        let name = match self {
            Self::Auto => return Ok(tools),
            Self::None => return Ok(None),
            Self::Named(name) => name,
        };
        let is_named = |tool: &ChatValue| {
            let function = chat_field(tool, "function").unwrap_or(tool);
            field_str(function, "name") == Some(name)
        };
        let tool = tools.into_iter().flatten().find(is_named);
        let tool = tool.ok_or_else(|| format!("tool_choice names undeclared tool {name:?}"))?;
        Ok(Some(vec![tool]))
    }
}

/// Refuses, before a request is queued and with status 400, what the backends would refuse later.
pub(crate) fn request_validator() -> RequestValidator {
    Arc::new(|params| {
        if params.prompt_ids.is_some() {
            return Err("token-ID completion prompts are unavailable on this backend".into());
        }
        if params.is_chat {
            tools_from_params(params, None)?;
        }
        Ok(())
    })
}

fn chat_values(values: &[Value]) -> Result<Vec<ChatValue>, String> {
    values.iter().map(chat_value).collect()
}

/// The tools for the prompt, after `tool_choice`.
fn tools_from_params(
    params: &GenerateParams,
    wire: Option<&WireChat>,
) -> Result<Option<Vec<ChatValue>>, String> {
    let choice = ToolChoice::parse(params.tool_choice.as_ref())?;
    let tools = match wire {
        Some(wire) => {
            let tools = wire.tools_json.as_deref().map(serde_json::from_str).transpose();
            tools.map_err(|e| e.to_string())?
        }
        None => params.tools.as_deref().map(chat_values).transpose()?,
    };
    choice.select(tools)
}

fn messages_from_params(
    params: &GenerateParams,
    wire: Option<&WireChat>,
) -> Result<Vec<ChatValue>, String> {
    if let Some(wire) = wire {
        return serde_json::from_str(&wire.messages_json).map_err(|e| e.to_string());
    }
    if !params.messages.is_empty() {
        return chat_values(&params.messages);
    }
    chat_values(&[serde_json::json!({"role": "user", "content": params.prompt})])
}

fn schema_value(format: &ResponseFormat) -> Result<Option<Value>, String> {
    match format {
        ResponseFormat::Text => Ok(None),
        ResponseFormat::JsonObject => Ok(Some(serde_json::json!({"type": "object"}))),
        ResponseFormat::JsonSchema(value) => Ok(Some(value.clone())),
    }
}

/// `.bssd` v2 pages are 64 tokens, so a shared snapshot is stored on that grid.
pub(crate) const SYS_SNAP_ALIGN: usize = 64;
/// Snapshots shorter than this are not worth an extra persist.
pub(crate) const SYS_SNAP_MIN: usize = 256;
const PREFIX_TOKEN_CACHE_CAP: usize = 16;

/// Align a leading system+tools prefix down to a `.bssd` page.
pub(crate) fn sys_snap_len(leading_system_prefix_tokens: usize) -> usize {
    (leading_system_prefix_tokens / SYS_SNAP_ALIGN) * SYS_SNAP_ALIGN
}

/// Whether HTTP serving should persist a shared system+tools snapshot.
pub(crate) fn should_persist_sys_snap(
    sys_snap_len: usize,
    prompt_len: usize,
    matched_prefix_len: usize,
) -> bool {
    sys_snap_len >= SYS_SNAP_MIN && sys_snap_len < prompt_len && matched_prefix_len < sys_snap_len
}

/// Exact-byte key for the leading system+tools tokenization cache.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct PrefixTokenCacheKey {
    json: Vec<u8>,
    effort: NemoChonkReasoningEffort,
    json_schema: Option<Vec<u8>>,
    add_generation_prompt: bool,
}

impl PrefixTokenCacheKey {
    pub(crate) fn new(
        json: Vec<u8>,
        effort: NemoChonkReasoningEffort,
        json_schema: Option<&Value>,
        add_generation_prompt: bool,
    ) -> Self {
        Self {
            json,
            effort,
            json_schema: json_schema.map(|schema| schema.to_string().into_bytes()),
            add_generation_prompt,
        }
    }
}

/// 16-entry LRU of leading system+tools tokens. Equality is the full key bytes.
#[derive(Debug, Default)]
pub(crate) struct PrefixTokenCache {
    entries: VecDeque<(PrefixTokenCacheKey, Vec<u32>)>,
}

impl PrefixTokenCache {
    pub(crate) fn get(&mut self, key: &PrefixTokenCacheKey) -> Option<Vec<u32>> {
        let index = self.entries.iter().position(|(held, _)| held == key)?;
        let entry = self.entries.remove(index).expect("just found");
        let tokens = entry.1.clone();
        self.entries.push_back(entry);
        Some(tokens)
    }

    pub(crate) fn put(&mut self, key: PrefixTokenCacheKey, tokens: Vec<u32>) {
        if let Some(index) = self.entries.iter().position(|(held, _)| held == &key) {
            self.entries.remove(index);
        }
        if self.entries.len() == PREFIX_TOKEN_CACHE_CAP {
            self.entries.pop_front();
        }
        self.entries.push_back((key, tokens));
    }

    #[cfg(test)]
    pub(crate) fn len(&self) -> usize {
        self.entries.len()
    }
}

fn prefix_token_cache() -> &'static Mutex<PrefixTokenCache> {
    static CACHE: OnceLock<Mutex<PrefixTokenCache>> = OnceLock::new();
    CACHE.get_or_init(|| Mutex::new(PrefixTokenCache::default()))
}

fn leading_system_tools_json(
    messages: &[ChatValue],
    tools: Option<&[ChatValue]>,
) -> Vec<u8> {
    let mut leading = Vec::new();
    for message in messages {
        match chat_str(chat_field(message, "role").unwrap_or(&ChatValue::Null)).unwrap_or("user") {
            "system" | "developer" => leading.push(message.clone()),
            _ => break,
        }
    }
    let tools = tools.unwrap_or(&[]);
    dumps_python(&ChatValue::Array({
        let mut items = leading;
        items.push(ChatValue::Array(tools.to_vec()));
        items
    }))
    .into_bytes()
}

fn chat_options_from_params(
    params: &GenerateParams,
    tools: Option<Vec<ChatValue>>,
) -> Result<NemoChonkChatOptions, String> {
    Ok(NemoChonkChatOptions {
        reasoning_effort: effort_from_params(params),
        json_schema: schema_value(&params.response_format)?,
        tools,
        add_generation_prompt: true,
    })
}

/// Tokenize one serve request and report the leading system+tools prefix length.
pub(crate) fn render_request_tokens_with_prefix(
    tokenizer: &TekkenTokenizer,
    params: &GenerateParams,
    wire: Option<&WireChat>,
) -> Result<(Vec<u32>, usize), String> {
    if !params.image_urls.is_empty() {
        return Err(TEXT_ONLY_REJECT.into());
    }
    reject_multimodal_inputs(params.image_urls.len(), 0).map_err(|_| TEXT_ONLY_REJECT.to_string())?;
    if let Some(ids) = &params.prompt_ids {
        return Ok((ids.clone(), 0));
    }
    if params.is_chat {
        let messages = messages_from_params(params, wire)?;
        let chat = chat_messages_from_wire(&messages)?;
        let tools = tools_from_params(params, wire)?;
        let opts = chat_options_from_params(params, tools.clone())?;
        let key = PrefixTokenCacheKey::new(
            leading_system_tools_json(&messages, tools.as_deref()),
            opts.reasoning_effort,
            opts.json_schema.as_ref(),
            opts.add_generation_prompt,
        );
        let cached = prefix_token_cache()
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(&key);
        let (tokens, prefix_len) = render_nemochonk_prompt_tokens_reusing_system_prefix(
            tokenizer,
            &chat,
            &opts,
            cached.as_deref(),
        )?;
        if cached.is_none() && prefix_len > 0 {
            prefix_token_cache()
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .put(key, tokens[..prefix_len].to_vec());
        }
        Ok((tokens, prefix_len))
    } else {
        Ok((tokenizer.encode(&params.prompt, true)?, 0))
    }
}

/// Tokenize one serve request the same way the single-lane NemoChonk backend does.
pub(crate) fn render_request_tokens(
    tokenizer: &TekkenTokenizer,
    params: &GenerateParams,
    wire: Option<&WireChat>,
) -> Result<Vec<u32>, String> {
    Ok(render_request_tokens_with_prefix(tokenizer, params, wire)?.0)
}

pub(crate) fn constraints_for(format: &ResponseFormat) -> Result<Option<Constraints>, String> {
    let Some(value) = schema_value(format)? else {
        return Ok(None);
    };
    match Schema::compile(&value)? {
        Schema::Constraints(rules) => Ok(Some(*rules)),
        Schema::Any => Ok(Some(Constraints::default())),
        Schema::Never => Err("json schema rejects every value".into()),
    }
}

fn next_tool_call_seq() -> u64 {
    static NEXT: AtomicU64 = AtomicU64::new(1);
    NEXT.fetch_add(1, Ordering::Relaxed)
}

fn process_call_nonce() -> u64 {
    static NONCE: OnceLock<u64> = OnceLock::new();
    *NONCE.get_or_init(|| {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos() as u64)
            .unwrap_or(0);
        nanos ^ ((std::process::id() as u64) << 32)
    })
}

pub(crate) fn map_stream_event(event: NemoChonkStreamEvent, tool_index: &mut usize) -> StreamEvent {
    match event {
        NemoChonkStreamEvent::Reasoning(text) => StreamEvent::Reasoning(text),
        NemoChonkStreamEvent::Content(text) => StreamEvent::Content(text),
        NemoChonkStreamEvent::ToolCall { name, arguments } => {
            let index = *tool_index;
            *tool_index += 1;
            StreamEvent::ToolCall {
                index,
                id: format!("nemochonk-{:x}-{}", process_call_nonce(), next_tool_call_seq()),
                name,
                arguments,
            }
        }
    }
}

/// What one generated token adds to the answer: text, then the control token if it is one.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct OutputPiece {
    pub text: String,
    pub control: Option<NemoChonkControl>,
}

impl OutputPiece {
    fn push_to(&self, out: &mut String) {
        out.push_str(&self.text);
        out.push_str(self.control.map_or("", NemoChonkControl::as_str));
    }
}

/// How an answer goes on after a token.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum OutputFlow {
    Continue,
    /// A stop string is complete.
    Stopped,
    /// The client is gone.
    Cancelled,
}

/// Turns the pieces of one answer into events: splits reasoning, content and tool calls, and ends
/// the content before a stop string. Reasoning and tool calls may contain one.
pub(crate) struct OutputStream {
    chat: bool,
    /// Tool calls are dropped if the request rules them out.
    tools: bool,
    parser: NemoChonkStreamParser,
    stop: Vec<String>,
    /// Content that may be the start of a stop string.
    held: StopText,
    stop_sequence: Option<String>,
    cancelled: bool,
    tool_calls: usize,
    reasoning_tokens: usize,
}

type Emit<'a> = &'a mut dyn FnMut(StreamEvent) -> bool;

impl OutputStream {
    pub(crate) fn new(params: &GenerateParams) -> Self {
        let choice = ToolChoice::parse(params.tool_choice.as_ref());
        Self {
            chat: params.is_chat,
            tools: choice != Ok(ToolChoice::None),
            parser: NemoChonkStreamParser::new(),
            stop: params.stop.clone(),
            held: StopText::default(),
            stop_sequence: None,
            cancelled: false,
            tool_calls: 0,
            reasoning_tokens: 0,
        }
    }

    /// Generated tokens of the reasoning, `[THINK]` and `[/THINK]` included. `None` if the answer
    /// is not a chat turn.
    pub(crate) fn reasoning_tokens(&self) -> Option<usize> {
        self.chat.then_some(self.reasoning_tokens)
    }

    pub(crate) fn has_reasoning(&self) -> bool {
        self.reasoning_tokens > 0
    }

    pub(crate) fn stop_sequence(&self) -> Option<String> {
        self.stop_sequence.clone()
    }

    /// Why the answer ended. `eos` tells whether its last token is `</s>`.
    pub(crate) fn finish_reason(&self, eos: bool) -> &'static str {
        if self.cancelled {
            "cancelled"
        } else if self.tool_calls > 0 {
            "tool_calls"
        } else if eos || self.stop_sequence.is_some() {
            "stop"
        } else {
            "length"
        }
    }

    fn flow(&self) -> OutputFlow {
        if self.cancelled {
            OutputFlow::Cancelled
        } else if self.stop_sequence.is_some() {
            OutputFlow::Stopped
        } else {
            OutputFlow::Continue
        }
    }

    fn send(&mut self, event: StreamEvent, emit: Emit<'_>) {
        self.cancelled = self.cancelled || !emit(event);
    }

    fn content(&mut self, text: String, emit: Emit<'_>) {
        let (ready, stop) = self.held.push(text, &self.stop);
        self.stop_sequence = stop.map(str::to_owned);
        if !ready.is_empty() {
            self.send(StreamEvent::Content(ready), emit);
        }
    }

    /// Sends what was held back, since no stop string comes of it.
    fn release_held(&mut self, emit: Emit<'_>) {
        let held = std::mem::take(&mut self.held.0);
        if !held.is_empty() {
            self.send(StreamEvent::Content(held), emit);
        }
    }

    fn text(&mut self, text: String, emit: Emit<'_>) {
        if !self.chat {
            return self.content(text, emit);
        }
        for event in self.parser.push(&text) {
            if self.flow() != OutputFlow::Continue {
                return;
            }
            match event {
                NemoChonkStreamEvent::Content(text) => self.content(text, emit),
                NemoChonkStreamEvent::ToolCall { .. } if !self.tools => {}
                event => {
                    let event = map_stream_event(event, &mut self.tool_calls);
                    self.send(event, emit);
                }
            }
        }
    }

    /// Takes the piece of one token.
    pub(crate) fn push(&mut self, piece: OutputPiece, emit: Emit<'_>) -> OutputFlow {
        if self.flow() != OutputFlow::Continue {
            return self.flow();
        }
        if !self.chat {
            let mut text = String::new();
            piece.push_to(&mut text);
            self.text(text, emit);
            return self.flow();
        }
        let opens = piece.control == Some(NemoChonkControl::Think);
        if self.parser.in_reasoning() || opens {
            self.reasoning_tokens += 1;
            self.send(StreamEvent::ReasoningTokens(self.reasoning_tokens), emit);
        }
        self.text(piece.text, emit);
        if let Some(control) = piece.control.filter(|_| self.flow() == OutputFlow::Continue) {
            self.release_held(emit);
            self.parser.control(control);
        }
        self.flow()
    }

    /// Ends the answer after `tail`, the last text of the decoder.
    pub(crate) fn finish(&mut self, tail: String, emit: Emit<'_>) {
        if self.flow() == OutputFlow::Continue {
            self.text(tail, emit);
        }
        if self.flow() == OutputFlow::Continue {
            self.release_held(emit);
        }
        self.parser.finish();
    }
}

/// Parse comma-separated `u32` token IDs from `BARE_NEMOCHONK_PROMPT_IDS`.
///
/// Whitespace around entries is trimmed. Empty input, empty entries,
/// non-numeric or out-of-range entries, and zero IDs are rejected.
pub fn parse_prompt_ids(raw: &str) -> Result<Vec<u32>, String> {
    if raw.trim().is_empty() {
        return Err("BARE_NEMOCHONK_PROMPT_IDS must not be empty".into());
    }
    let mut ids = Vec::new();
    for entry in raw.split(',') {
        let entry = entry.trim();
        if entry.is_empty() {
            return Err(format!(
                "BARE_NEMOCHONK_PROMPT_IDS contains an empty entry: {raw:?}"
            ));
        }
        let id: u32 = entry.parse().map_err(|_| {
            format!("BARE_NEMOCHONK_PROMPT_IDS contains an invalid token id: {entry:?}")
        })?;
        if id == 0 {
            return Err("BARE_NEMOCHONK_PROMPT_IDS must not contain zero token ids".into());
        }
        ids.push(id);
    }
    Ok(ids)
}

fn prompt_ids_from_env() -> Result<Option<Vec<u32>>, String> {
    match std::env::var("BARE_NEMOCHONK_PROMPT_IDS") {
        Err(std::env::VarError::NotPresent) => Ok(None),
        Err(std::env::VarError::NotUnicode(value)) => Err(format!(
            "BARE_NEMOCHONK_PROMPT_IDS is not valid Unicode: {value:?}"
        )),
        Ok(raw) => parse_prompt_ids(&raw).map(Some),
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
    /// With control tokens spelled out, and with `tail`.
    text: String,
    /// What the decoder still held at the end. `on_token` did not get it.
    tail: String,
    prefill_ms: f64,
    decode_ms: f64,
    decode_tok_s: f64,
    ttft_ms: f64,
    spec: SpecStats,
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

/// Generates until `</s>`, `max_new` tokens, the end of the context, or until `on_token` returns
/// `false`. Stop strings are up to `on_token`.
fn generate(
    loaded: &mut Loaded,
    prompt: &[u32],
    max_new: usize,
    sampling: &SamplingParams,
    schema: Option<&Constraints>,
    allow_thinking: bool,
    on_token: impl FnMut(OutputPiece) -> Result<bool, String>,
) -> Result<GenResult, String> {
    let before = SpecStats::read(&loaded.engine);
    let dump = std::env::var_os("BARE_NEMOCHONK_DUMP_LOGITS").is_some();
    let result = if schema.is_none() && !dump {
        generate_speculative(loaded, prompt, max_new, sampling, on_token)?
    } else {
        generate_plain(loaded, prompt, max_new, sampling, schema, allow_thinking, on_token)?
    };
    Ok(GenResult {
        spec: SpecStats::read(&loaded.engine).since(before),
        ..result
    })
}

/// The text and the control token that `token` stands for. Other special tokens give nothing.
pub(crate) fn decode_output_token(
    decoder: &mut TekkenStreamDecoder,
    tokenizer: &TekkenTokenizer,
    token: u32,
) -> Result<OutputPiece, String> {
    let control = NemoChonkControl::from_token(tokenizer, token);
    let text = match control {
        // Half a character before it stays half.
        Some(_) => decoder.flush(),
        None => decoder.push(tokenizer, token, true)?,
    };
    Ok(OutputPiece { text, control })
}

fn generate_speculative(
    loaded: &mut Loaded,
    prompt: &[u32],
    max_new: usize,
    sampling: &SamplingParams,
    mut on_token: impl FnMut(OutputPiece) -> Result<bool, String>,
) -> Result<GenResult, String> {
    let t_pre = Instant::now();
    let eos = loaded.tokenizer.eos_id()?;
    let mut decoder = TekkenStreamDecoder::new();
    let mut text = String::new();
    let mut first: Option<Instant> = None;
    let mut stream_err: Option<String> = None;
    let tokenizer = &loaded.tokenizer;
    let out = loaded.engine.generate_speculative(prompt, max_new, sampling, &mut |tokens| {
        for &token in tokens {
            first.get_or_insert_with(Instant::now);
            let piece = match decode_output_token(&mut decoder, tokenizer, token) {
                Ok(piece) => piece,
                Err(err) => {
                    stream_err = Some(err);
                    return false;
                }
            };
            piece.push_to(&mut text);
            match on_token(piece) {
                Ok(true) => {}
                Ok(false) => return false,
                Err(err) => {
                    stream_err = Some(err);
                    return false;
                }
            }
            if token == eos {
                return false;
            }
        }
        true
    })?;
    if let Some(err) = stream_err {
        return Err(err);
    }
    let tail = decoder.flush();
    text.push_str(&tail);
    let ttft_ms = first
        .map(|t| t.duration_since(t_pre).as_secs_f64() * 1000.0)
        .unwrap_or(out.prefill_ms);
    Ok(GenResult {
        token_ids: out.token_ids,
        text,
        tail,
        prefill_ms: out.prefill_ms,
        decode_ms: out.decode_ms,
        decode_tok_s: out.decode_tok_s,
        ttft_ms,
        spec: SpecStats::default(),
    })
}

fn generate_plain(
    loaded: &mut Loaded,
    prompt: &[u32],
    max_new: usize,
    sampling: &SamplingParams,
    schema: Option<&Constraints>,
    allow_thinking: bool,
    mut on_token: impl FnMut(OutputPiece) -> Result<bool, String>,
) -> Result<GenResult, String> {
    let t_pre = Instant::now();
    let reuse = loaded.engine.prepare_prompt(prompt)?;
    if reuse >= prompt.len() {
        return Err("prompt leaves no suffix after prefix reuse".into());
    }
    loaded.engine.prefill(&prompt[reuse..])?;
    let prefill_ms = t_pre.elapsed().as_secs_f64() * 1000.0;
    let vocab = loaded.engine.vocab_size();
    dump_first_step_logits(loaded.engine.logits(), vocab)?;
    let eos = loaded.tokenizer.eos_id()?;
    let mut rng = Rng::from_seed(sampling.seed);
    let mut history = sampling.history(prompt);
    let tokenizer = &loaded.tokenizer;
    let mut structured = match schema {
        Some(constraints) => {
            let build = || TokenVocabulary::from_tekken(tokenizer);
            let mut sampler = StructuredSampler::for_nemochonk(
                cached_vocabulary(&mut loaded.vocabulary, build)?,
                constraints,
                sampling.clone(),
                allow_thinking,
            )?;
            sampler.set_history(sampling.history(prompt));
            Some(sampler)
        }
        None => None,
    };
    let mut decoder = TekkenStreamDecoder::new();
    let mut token_ids = Vec::new();
    let mut text = String::new();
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
        let piece = decode_output_token(&mut decoder, tokenizer, token)?;
        piece.push_to(&mut text);
        if !on_token(piece)? {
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
        if step + 1 >= limit {
            break;
        }
        loaded.engine.decode_step(token)?;
    }
    let tail = decoder.flush();
    text.push_str(&tail);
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
        tail,
        prefill_ms,
        decode_ms,
        decode_tok_s,
        ttft_ms,
        spec: SpecStats::default(),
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
    let prompt = match prompt_ids_from_env()? {
        Some(ids) => ids,
        None => render_run_prompt(&loaded.tokenizer, req.prompt, req.raw, opts)?,
    };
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
        structured_allow_thinking(!req.raw, opts.reasoning_effort),
        |_| Ok(true),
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
    println!("Execution  : {}", loaded.modes().execution_label());
    if loaded.engine.has_mtp() {
        println!("MTP        : {}", format_mtp_stats(result.spec.mtp));
    }
    if loaded.engine.has_dflash2() {
        println!(
            "DFlash-2   : K={} {}",
            loaded.engine.dflash2_draft_len(),
            format_mtp_stats(result.spec.dflash2)
        );
    }
    if opts.codrafter {
        let stats = result.spec.codrafter;
        println!(
            "Co-drafter : hits {} drafted {} accepted {}",
            stats.hits, stats.drafted_tokens, stats.accepted_tokens
        );
    }
    print_vmm(loaded.engine.vmm_stats());
    println!("Output Hash: {}", output_hash(&result.token_ids));
    eprintln!("{}", loaded.modes().summary(result.spec));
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
    if opts.eval_nll {
        let modes = loaded.modes();
        let t = Instant::now();
        let nll = loaded.engine.eval_prefill_nll(&prompt)?;
        let eval_ms = t.elapsed().as_secs_f64() * 1000.0;
        let json = serde_json::json!({
            "model": dir.to_string_lossy(),
            "prompt_tokens": prompt.len(),
            "cold_load_ms": loaded.load_ms,
            "eval_ms": eval_ms,
            "execution": modes.execution_json(),
            "nll": {
                "evaluated_tokens": nll.evaluated_tokens,
                "mean_nll": nll.mean_nll,
                "perplexity": nll.perplexity,
                "target_top1_matches": nll.target_top1_matches,
                "target_top1_acc": nll.target_top1_acc,
                "top1_ids": nll.top1_ids,
                "token_nlls": nll.token_nlls,
            },
        });
        let prefix = format!(
            "Execution: {}\nEval NLL: {:.6} (ppl {:.4}, top1 {:.2}% over {} tokens, {:.1} ms)\n",
            modes.execution_label(),
            nll.mean_nll,
            nll.perplexity,
            nll.target_top1_acc * 100.0,
            nll.evaluated_tokens,
            eval_ms,
        );
        let line = format!("BARE_BENCH_JSON {json}\n");
        if let Some(path) = json_out {
            std::fs::write(path, serde_json::to_string_pretty(&json).unwrap_or_else(|_| json.to_string()))
                .map_err(|e| format!("failed to write {path}: {e}"))?;
        }
        return Ok(prefix + &line);
    }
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
            |_| Ok(true),
        )?;
    }
    let mut samples = Vec::new();
    let mut hashes = Vec::new();
    let mut spec = SpecStats::default();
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
            |_| Ok(true),
        )?;
        hashes.push(output_hash(&result.token_ids));
        let prefill_tok_s = prompt.len() as f64 / (result.prefill_ms / 1000.0).max(f64::EPSILON);
        spec = spec.plus(result.spec);
        let drafts = result.spec.total();
        samples.push(crate::bench_cli::IterStat {
            solospec: None,
            prompt_tokens: prompt.len(),
            cached_tokens: 0,
            output_tokens: result.token_ids.len(),
            decode_tok_s: result.decode_tok_s,
            ttft_ms: result.ttft_ms,
            took_ms: t.elapsed().as_secs_f64() * 1000.0,
            prefill_tok_s,
            accept_rate_pct: accept_rate_pct(drafts),
            mean_k: drafts.mean_accepted_per_round(),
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
    let prefill_tok_s = samples.iter().map(|s| s.prefill_tok_s).sum::<f64>() / iters as f64;
    let decode_tok_s = samples.iter().map(|s| s.decode_tok_s).sum::<f64>() / iters as f64;
    let mtp_mean = spec.mtp.mean_accepted_per_round();
    let modes = loaded.modes();
    let mut json = serde_json::json!({
        "model": dir.to_string_lossy(),
        "spec": modes.drafts(),
        "prompt_tokens": prompt.len(),
        "completion_tokens": samples.last().map(|s| s.output_tokens).unwrap_or(0),
        "cold_load_ms": loaded.load_ms,
        "ttft_ms": samples.iter().map(|s| s.ttft_ms).sum::<f64>() / iters as f64,
        "prefill_tok_s": prefill_tok_s,
        "decode_tok_s": decode_tok_s,
        "mtp_mean_accepted": mtp_mean,
        "output_hash": hash,
        "vmm_committed_bytes": stats.committed_bytes,
        "vmm_reserved_bytes": stats.reserved_bytes,
        "vmm_peak_committed_bytes": stats.peak_committed_bytes,
        "warmup": opts.warmup,
        "iters": iters,
        "execution": modes.execution_json(),
    });
    if let Value::Object(fields) = &mut json {
        fields.extend(modes.stats_json(spec));
    }
    eprintln!("{}", modes.summary(spec));
    let mut prefix = format!(
        "Execution: {}\nPrefill tok/s: {prefill_tok_s:.2}\nDecode tok/s: {decode_tok_s:.2}\n",
        modes.execution_label()
    );
    if loaded.engine.has_mtp() {
        prefix.push_str(&format!("MTP mean accepted: {mtp_mean:.2}\n"));
    }
    if modes.dflash2 {
        prefix.push_str(&format!(
            "DFlash-2 mean accepted (K={}): {:.2}\n",
            loaded.engine.dflash2_draft_len(),
            spec.dflash2.mean_accepted_per_round()
        ));
    }
    if modes.codrafter {
        prefix.push_str(&format!(
            "Co-drafter hits/accepted: {} / {}\n",
            spec.codrafter.hits, spec.codrafter.accepted_tokens
        ));
    }
    prefix.push_str(&format!(
        "Output Hash: {hash}\nVMM committed/peak: {} / {}\n",
        crate::vmm_cli::format_bytes_human(stats.committed_bytes as u64),
        crate::vmm_cli::format_bytes_human(stats.peak_committed_bytes as u64),
    ));
    let mut provenance = crate::bench_cli::Provenance::new(
        crate::bench_cli::path_label(dir),
        modes.weights_label().to_owned(),
        modes.drafts(),
        Some(loaded.engine.max_seq_len()),
    );
    provenance.linear_drafter = modes.drafter_label();
    let report = crate::bench_cli::LocalReport {
        model_id: crate::bench_cli::path_label(dir),
        mode_summary: crate::bench_cli::join_mode("local", &[modes.exec_mode.as_str()], opts.warmup, iters),
        iterations: samples,
        cold_load_ms: loaded.load_ms,
        output_hash: Some(hash),
        provenance,
        json,
        presentation,
    };
    let report = match json_out {
        Some(path) => crate::bench_cli::render_local_file(report, path)?,
        None => crate::bench_cli::render_local(report),
    };
    Ok(prefix + &report)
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

/// Opens the store of `--ssd-cache-dir`, if one was asked for.
fn open_store(cfg: Option<&SsdCacheConfig>) -> Result<Option<V2Store>, String> {
    let open = |cfg: &SsdCacheConfig| {
        V2Store::open_with_config(V2StoreConfig {
            dir: cfg.dir.clone(),
            max_bytes: cfg.max_bytes,
            ..Default::default()
        })
        .map_err(|e| format!("{}: {e}", cfg.dir.display()))
    };
    cfg.map(open).transpose()
}

/// HTTP / direct-chat backend for one NemoChonk sequence.
pub struct NemoChonkBackend {
    loaded: Loaded,
    model_id: String,
    /// Directory of the store behind the engine's prefix cache.
    store_dir: Option<PathBuf>,
    /// Set after a turn that is not saved yet: whether it had reasoning.
    unsaved_turn: Option<bool>,
}

impl NemoChonkBackend {
    pub fn load(dir: &Path, model_id: String, opts: &NemoChonkCliOptions) -> Result<Self, String> {
        // First, since it fails at once if another process has the store.
        let store = open_store(opts.ssd_cache.as_ref())?;
        Ok(Self {
            loaded: Loaded::load_with_store(dir, opts, store)?,
            model_id,
            store_dir: opts.ssd_cache.as_ref().map(|ssd| ssd.dir.clone()),
            unsaved_turn: None,
        })
    }

    /// The checkpoint store and its directory.
    fn store(&self) -> Result<(&V2Store, &Path), CheckpointError> {
        let store = self.loaded.engine.prefix_cache().and_then(|c| c.l2());
        let dir = self.store_dir.as_deref();
        store.zip(dir).ok_or(CheckpointError::Unsupported)
    }

    /// Runs `f` with the engine, the checkpoint store, and its directory.
    fn with_store<T>(
        &mut self,
        f: impl FnOnce(&mut NemoChonkEngine, &mut V2Store, &Path) -> Result<T, CheckpointError>,
    ) -> Result<T, CheckpointError> {
        let dir = self.store_dir.as_deref();
        let dir = dir.ok_or(CheckpointError::Unsupported)?;
        let engine = &mut self.loaded.engine;
        engine
            .with_prefix_store(|engine, store| f(engine, store, dir))
            .unwrap_or(Err(CheckpointError::Unsupported))
    }

    fn ssd_restores(&self) -> u64 {
        let cache = self.loaded.engine.prefix_cache();
        cache.map_or(0, |cache| cache.stats().l2_restores)
    }

    pub fn capacity(&self) -> usize {
        self.loaded.engine.max_seq_len()
    }

    fn request_tokens(
        &self,
        params: &GenerateParams,
        wire: Option<&WireChat>,
    ) -> Result<Vec<u32>, String> {
        render_request_tokens(&self.loaded.tokenizer, params, wire)
    }

    fn request_tokens_with_prefix(
        &self,
        params: &GenerateParams,
        wire: Option<&WireChat>,
    ) -> Result<(Vec<u32>, usize), String> {
        render_request_tokens_with_prefix(&self.loaded.tokenizer, params, wire)
    }

    fn run_wire(
        &mut self,
        params: &GenerateParams,
        wire: Option<&WireChat>,
        on_event: &mut dyn FnMut(StreamEvent) -> bool,
    ) -> Result<GenerateStats, String> {
        let t_request = Instant::now();
        let (prompt, leading_system_prefix_tokens) =
            self.request_tokens_with_prefix(params, wire)?;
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
        let sys_snap = sys_snap_len(leading_system_prefix_tokens);
        // Refuse the request before it changes anything.
        let constraints = constraints_for(&params.response_format)?;
        if constraints.is_some() {
            let tokenizer = &self.loaded.tokenizer;
            let build = || TokenVocabulary::from_tekken(tokenizer);
            cached_vocabulary(&mut self.loaded.vocabulary, build)?;
        }
        // For callers that do not call `after_turn`.
        let ssd_spilled = self.after_turn();
        let restores = self.ssd_restores();
        let mut reuse = self.loaded.engine.prepare_prompt(&prompt)?;
        let mut stats = GenerateStats {
            ssd_spilled,
            ssd_restored: reuse > 0 && self.ssd_restores() > restores,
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
        let effort = effort_from_params(params);
        let allow_thinking = structured_allow_thinking(params.is_chat, effort);
        // A client that leaves during a long prompt is noticed after each pass.
        let mut connected = true;
        if should_persist_sys_snap(sys_snap, prompt.len(), reuse) {
            // `prefill` records a boundary at the snapshot. The rest of the prompt
            // recaptures the Turn-2 boundary after the full prefill.
            self.loaded
                .engine
                .prefill(&prompt[reuse..sys_snap])?;
            if let Err(e) = self.loaded.engine.persist_prefix(false) {
                eprintln!("NemoChonk: cannot save the system prefix: {e}");
            }
            connected = on_event(StreamEvent::PrefillTokens(sys_snap - reuse));
            if !connected {
                stats.finish_reason = "cancelled".into();
                return Ok(stats);
            }
            reuse = sys_snap;
        }
        let ran = self.loaded.engine.prefill_ahead(&prompt[reuse..], &mut |tokens| {
            connected = on_event(StreamEvent::PrefillTokens(tokens));
            connected
        })?;
        if !connected {
            // What ran stays for the next request.
            stats.finish_reason = "cancelled".into();
            return Ok(stats);
        }
        let mut last_pass = Some(prompt.len() - reuse - ran);
        let mut output = OutputStream::new(params);
        let result = generate(
            &mut self.loaded,
            &prompt,
            params.max_tokens,
            &sampling,
            constraints.as_ref(),
            allow_thinking,
            |piece| {
                if let Some(tokens) = last_pass.take() {
                    on_event(StreamEvent::PrefillTokens(tokens));
                }
                if !on_event(StreamEvent::OutputTokens(1)) {
                    output.cancelled = true;
                    return Ok(false);
                }
                stats
                    .ttft_ms
                    .get_or_insert_with(|| t_request.elapsed().as_secs_f64() * 1000.0);
                Ok(output.push(piece, on_event) == OutputFlow::Continue)
            },
        )?;
        output.finish(result.tail, on_event);
        stats.completion_tokens = result.token_ids.len();
        stats.decode_tok_s = Some(result.decode_tok_s);
        stats.reasoning_tokens = output.reasoning_tokens();
        stats.stop_sequence = output.stop_sequence();
        let drafts = result.spec.total();
        if drafts.rounds > 0 {
            stats.accept_rate_pct = Some(accept_rate_pct(drafts));
            stats.mean_k = Some(drafts.drafted_tokens as f64 / drafts.rounds as f64);
            stats.accepted_per_round = Some(drafts.mean_accepted_per_round());
        }
        let eos = self.loaded.tokenizer.eos_id()?;
        let ended = result.token_ids.last() == Some(&eos);
        stats.finish_reason = output.finish_reason(ended).into();
        self.unsaved_turn = Some(output.has_reasoning());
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
            denied_total: self.loaded.engine.vmm_denied_total(),
        })
    }

    fn after_turn(&mut self) -> bool {
        let Some(reasoning) = self.unsaved_turn.take() else {
            return false;
        };
        // The next prompt may leave the reasoning out, and then continues the last one only.
        self.loaded
            .engine
            .persist_prefix(reasoning)
            .unwrap_or_else(|e| {
                eprintln!("NemoChonk: cannot save the turn: {e}");
                false
            })
    }

    fn request_validator(&self) -> RequestValidator {
        request_validator()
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
        self.store()?;
        if let Some(tag) = &req.tag {
            validate_checkpoint_tag(tag)?;
        }
        if self.loaded.engine.resident_tokens().is_empty() {
            return Err(CheckpointError::NotFound("no committed conversation".into()));
        }
        self.with_store(|engine, store, dir| {
            let tag = req.tag.as_deref();
            let report = engine
                .save_v2_checkpoint(store, None, tag, None, model_tier(req.tier))
                .map_err(CheckpointError::Io)?;
            Ok(SaveCheckpointResponse {
                checkpoint: checkpoint_summary(store, dir, report.ckpt_id, req.tag.clone())?,
                written_bytes: report.bytes_written,
            })
        })
    }

    fn restore_checkpoint(
        &mut self,
        req: &RestoreCheckpointRequest,
    ) -> Result<RestoreCheckpointResponse, CheckpointError> {
        self.store()?;
        let sel = selector(&req.selector)?;
        let report = self.with_store(|engine, store, _| {
            engine
                .restore_v2_checkpoint(store, sel, model_tier(req.min_tier))
                .map_err(CheckpointError::Io)
        })?;
        Ok(RestoreCheckpointResponse {
            id: report.ckpt_id.0,
            tier: wire_tier(report.achieved_tier),
            restored_tokens: report.restored_tokens as u32,
            reprefill_tokens: 0,
        })
    }

    fn list_checkpoints(&self) -> Result<Vec<CheckpointSummaryDto>, CheckpointError> {
        let (store, dir) = self.store()?;
        let pins = store.list_checkpoints().map_err(checkpoint_error)?;
        let status = inspect_v2_store(dir).map_err(CheckpointError::Io)?;
        pins.into_iter()
            .map(|pin| {
                let tag = status
                    .checkpoints
                    .iter()
                    .find(|c| c.ckpt_id == pin.ckpt_id)
                    .and_then(|c| c.tags.first())
                    .cloned();
                checkpoint_summary(store, dir, CkptId(pin.ckpt_id), tag)
            })
            .collect()
    }

    fn verify_checkpoint(
        &self,
        sel: &CheckpointSelectorDto,
    ) -> Result<VerifyCheckpointResponse, CheckpointError> {
        let (store, dir) = self.store()?;
        let report = store.verify(selector(sel)?).map_err(checkpoint_error)?;
        let summary = checkpoint_summary(store, dir, report.ckpt_id, None)?;
        Ok(VerifyCheckpointResponse {
            id: summary.id,
            valid: report.mutable_state_ok,
            pages_checked: report.verified_pages as u32,
            bytes_checked: summary.stored_bytes,
            error: None,
        })
    }

    fn unpin_checkpoint(&mut self, sel: &CheckpointSelectorDto) -> Result<(), CheckpointError> {
        self.store()?;
        let sel = selector(sel)?;
        self.with_store(|_, store, _| {
            let id = match sel {
                bare_model::prefix_cache::ssd_cache::v2_store::V2Selector::Id(id) => id,
                bare_model::prefix_cache::ssd_cache::v2_store::V2Selector::Tag(tag) => store
                    .resolve_tag(tag)
                    .map_err(checkpoint_error)?
                    .ok_or_else(|| CheckpointError::NotFound(tag.into()))?,
            };
            store.unpin_checkpoint(id).map_err(checkpoint_error)
        })
    }
}

fn attach_shortlist_multilane(
    engine: &mut NemoChonkMultiLaneEngine,
    dir: &Path,
    opts: &NemoChonkCliOptions,
) -> Result<(), String> {
    if !engine.has_mtp() {
        return Ok(());
    }
    match nemochonk_mtp_head_mode(
        engine.vocab_size(),
        opts.shortlist_len,
        opts.no_shortlist,
        full_mtp_head_from_env(),
        q4_mtp_head_from_env(),
    ) {
        MtpDraftHeadMode::FullBf16 => {
            engine.set_shortlist(None)?;
            engine.set_q4_draft_head(false)?;
            Ok(())
        }
        MtpDraftHeadMode::ShortlistBf16(cap) => {
            let shortlist = DraftShortlist::for_nemochonk(dir, cap)?;
            engine.set_shortlist(Some(shortlist))
        }
        MtpDraftHeadMode::FullQ4 => engine.set_q4_draft_head(true),
    }
}

impl multilane::NemoChonkLaneRuntime for NemoChonkMultiLaneEngine {
    fn num_lanes(&self) -> usize {
        NemoChonkMultiLaneEngine::num_lanes(self)
    }

    fn max_seq_len(&self) -> usize {
        NemoChonkMultiLaneEngine::max_seq_len(self)
    }

    fn vocab_size(&self) -> usize {
        NemoChonkMultiLaneEngine::vocab_size(self)
    }

    fn eos_token_id(&self) -> u32 {
        NemoChonkMultiLaneEngine::eos_token_id(self)
    }

    fn fast_prefill(&self) -> bool {
        NemoChonkMultiLaneEngine::fast_prefill(self)
    }

    fn vmm_stats(&self) -> VmmSlabStats {
        NemoChonkMultiLaneEngine::vmm_stats(self)
    }

    fn vmm_denied_total(&self) -> u64 {
        NemoChonkMultiLaneEngine::vmm_denied_total(self)
    }

    fn lane_is_valid(&self, lane: usize) -> bool {
        NemoChonkMultiLaneEngine::lane_is_valid(self, lane)
    }

    fn reset_lane(&mut self, lane: usize) -> Result<(), String> {
        NemoChonkMultiLaneEngine::reset_lane(self, lane)
    }

    fn release_drafters(&mut self) {
        NemoChonkMultiLaneEngine::release_drafters(self);
    }

    fn lane_resident_tokens(&self, lane: usize) -> &[u32] {
        NemoChonkMultiLaneEngine::lane_resident_tokens(self, lane)
    }

    fn capture_lane_prompt_boundary(&mut self, lane: usize) -> Result<(), String> {
        NemoChonkMultiLaneEngine::capture_lane_prompt_boundary(self, lane)
    }

    fn lane_prompt_boundary_tokens(&self, lane: usize) -> Option<&[u32]> {
        NemoChonkMultiLaneEngine::lane_prompt_boundary_tokens(self, lane)
    }

    fn rewind_lane_to_prompt_boundary(
        &mut self,
        lane: usize,
        prompt: &[u32],
    ) -> Result<Option<usize>, String> {
        NemoChonkMultiLaneEngine::rewind_lane_to_prompt_boundary(self, lane, prompt)
    }

    fn stored_prefixes(&mut self, prompt: &[u32]) -> Vec<(usize, NemoChonkPrefixSource)> {
        NemoChonkMultiLaneEngine::stored_prefixes(self, prompt)
    }

    fn restore_lane(
        &mut self,
        lane: usize,
        source: NemoChonkPrefixSource,
    ) -> Result<usize, String> {
        NemoChonkMultiLaneEngine::restore_lane(self, lane, source)
    }

    fn persist_lane(&mut self, lane: usize, boundary: bool) -> Result<bool, String> {
        NemoChonkMultiLaneEngine::persist_lane(self, lane, boundary)
    }

    fn persist_lane_async(&mut self, lane: usize, boundary: bool) -> Result<bool, String> {
        NemoChonkMultiLaneEngine::persist_lane_async(self, lane, boundary)
    }

    fn poll_pending_spills(&mut self) {
        NemoChonkMultiLaneEngine::poll_pending_spills(self);
    }

    fn flush_pending_spills(&mut self) {
        NemoChonkMultiLaneEngine::flush_pending_spills(self);
    }

    fn prefill_lane_chunk(
        &mut self,
        lane: usize,
        tokens: &[u32],
        predict: bool,
    ) -> Result<(), String> {
        NemoChonkMultiLaneEngine::prefill_lane_chunk(self, lane, tokens, predict)
    }

    fn lane_logits(&self, lane: usize) -> &[f32] {
        NemoChonkMultiLaneEngine::lane_logits(self, lane)
    }

    fn decode_lanes_batch(
        &mut self,
        lanes: &[usize],
        tokens: &[u32],
    ) -> Result<Vec<Vec<f32>>, NemoChonkBatchError> {
        NemoChonkMultiLaneEngine::decode_lanes_batch(self, lanes, tokens)
    }

    fn single_lane_spec_step(
        &mut self,
        lane: usize,
        anchor: u32,
        max_steps: usize,
        sampling: &SamplingParams,
        history: &mut bare_model::sampling::TokenHistory,
        rng: &mut Rng,
    ) -> Result<LaneSpecStep, String> {
        NemoChonkMultiLaneEngine::single_lane_spec_step(
            self, lane, anchor, max_steps, sampling, history, rng,
        )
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

pub fn serve_nemochonk_multilane(
    dir: &Path,
    model_id: String,
    opts: &NemoChonkCliOptions,
    batch_lanes: usize,
    bind_addr: &str,
    mut config: ServeConfig,
) -> Result<(), String> {
    apply_serve_sampling_defaults(&mut config.sampling_defaults);
    let cfg = NemoChonkConfig::from_dir(dir)?;
    let tokenizer = TekkenTokenizer::from_dir(dir)?;
    let max_seq_len = opts
        .max_seq_len
        .unwrap_or(DEFAULT_MAX_SEQ_LEN)
        .min(cfg.max_position_embeddings.max(1));
    if max_seq_len == 0 {
        return Err("--max-seq-len must be > 0".into());
    }
    let mut engine_options = opts.engine_options(max_seq_len)?;
    engine_options.prefix_store = open_store(opts.ssd_cache.as_ref())?;
    let mut engine = NemoChonkMultiLaneEngine::load(
        dir,
        NemoChonkMultiLaneOptions {
            engine: engine_options,
            num_lanes: batch_lanes,
        },
    )?;
    attach_shortlist_multilane(&mut engine, dir, opts)?;
    let engine_max_seq_len = engine.max_seq_len();
    let codec = Arc::new(multilane::TekkenNemoChonkCodec::new(tokenizer));
    let backend = multilane::NemoChonkMultiLaneBackend::new(engine, codec, model_id)?;
    if config.on_listening.is_none() {
        println!(
            "bare serve listening on http://{bind_addr} (nemochonk multi-lane, batch_lanes={batch_lanes}, max_seq_len={}, auth={})",
            engine_max_seq_len,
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
pub(crate) mod tests {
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
        let chat = chat_messages_from_wire(&chat_values(&messages).unwrap()).unwrap();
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
                assert_eq!(field_str(&tool_calls[0].arguments, "city"), Some("Paris"));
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
        assert_eq!(params.nemochonk_reasoning_effort(), "high");
        let params = GenerateParams {
            reasoning_effort: 0.95,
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
            tools: Some(tools(&["lookup"])),
            json_schema: Some(json!({"type": "object"})),
            add_generation_prompt: true,
        };
        assert_eq!(opts.reasoning_effort, NemoChonkReasoningEffort::High);
        assert_eq!(names(&opts.tools), ["lookup"]);
        assert_eq!(chat_effort(0.0, false), 0.7);
        assert_eq!(chat_effort(0.9, true), 0.7);
        assert_eq!(chat_effort(0.99, true), 0.99);
    }

    #[test]
    fn numeric_effort_matches_the_http_levels() {
        for (raw, want) in [
            ("0", NemoChonkReasoningEffort::None),
            ("0.2", NemoChonkReasoningEffort::Low),
            ("0.7", NemoChonkReasoningEffort::High),
            ("0.9", NemoChonkReasoningEffort::High),
            ("0.95", NemoChonkReasoningEffort::Max),
            ("1.0", NemoChonkReasoningEffort::Max),
        ] {
            assert_eq!(parse_reasoning_effort(Some(raw)).unwrap(), want, "{raw}");
            let params = GenerateParams {
                reasoning_effort: raw.parse().unwrap(),
                ..GenerateParams::default()
            };
            assert_eq!(effort_from_params(&params), want, "{raw}");
        }
    }

    #[test]
    fn structured_allow_thinking_is_false_only_for_none() {
        use NemoChonkReasoningEffort::{High, Low, Max, None as EffortNone};
        assert!(!structured_allow_thinking(true, EffortNone));
        assert!(structured_allow_thinking(true, Low));
        assert!(structured_allow_thinking(true, High));
        assert!(structured_allow_thinking(true, Max));
        assert!(!structured_allow_thinking(false, High));
        assert!(!structured_allow_thinking(false, EffortNone));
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
        let err = chat_messages_from_wire(&chat_values(&messages).unwrap()).unwrap_err();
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
        parser.control(NemoChonkControl::Think);
        let mut events = parser.push("plan");
        parser.control(NemoChonkControl::EndThink);
        events.extend(parser.push("hello"));
        parser.control(NemoChonkControl::ToolCalls);
        events.extend(parser.push("lookup"));
        parser.control(NemoChonkControl::Args);
        events.extend(parser.push("{\"city\":\"Paris\"}"));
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

    #[test]
    fn tool_call_ids_are_unique_across_requests() {
        let make = || {
            let mut idx = 0usize;
            map_stream_event(
                NemoChonkStreamEvent::ToolCall {
                    name: "fn".into(),
                    arguments: "{}".into(),
                },
                &mut idx,
            )
        };
        let (first, second) = (make(), make());
        match (first, second) {
            (
                StreamEvent::ToolCall {
                    index: i1, id: id1, ..
                },
                StreamEvent::ToolCall {
                    index: i2, id: id2, ..
                },
            ) => {
                assert_eq!((i1, i2), (0, 0));
                assert_ne!(id1, id2);
                assert!(id1.starts_with("nemochonk-"));
                assert!(id2.starts_with("nemochonk-"));
            }
            other => panic!("expected tool calls, got {other:?}"),
        }
    }

    #[test]
    fn default_drafter_loads_mtp_unless_disabled() {
        fn requested(drafter_none: bool, no_mtp: bool) -> bool {
            !drafter_none && !no_mtp
        }
        assert!(requested(false, false));
        assert!(!requested(true, false));
        assert!(!requested(false, true));
        assert!(!requested(true, true));
        let opts = NemoChonkCliOptions::default();
        assert!(opts.use_mtp);
        assert_eq!(NEMOCHONK_MTP_DEPTH, 3);
        assert!(!opts.no_shortlist);
        assert_eq!(opts.shortlist_len, None);
        assert!(crate::nemochonk_mtp(&crate::DrafterChoice::Auto, false).unwrap());
        assert!(!crate::nemochonk_mtp(
            &crate::DrafterChoice::Dflash2(Some("none".into())),
            false
        )
        .unwrap());
        assert!(crate::nemochonk_mtp(
            &crate::DrafterChoice::Dflash2(Some("mtp".into())),
            false
        )
        .unwrap());
    }

    fn args(list: &[&str]) -> Vec<String> {
        list.iter().map(|arg| arg.to_string()).collect()
    }

    /// A directory with the two files of a DFlash-2 drafter.
    fn drafter_dir(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("bare-nemochonk-{name}-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        for file in ["config.json", "model.safetensors"] {
            std::fs::write(dir.join(file), b"{}").unwrap();
        }
        dir
    }

    fn resolve(
        flags: &NemoChonkFlags,
        choice: crate::DrafterChoice,
        steps: Option<usize>,
        env: &[(&str, &str)],
    ) -> Result<NemoChonkModes, String> {
        NemoChonkModes::resolve(flags, &choice, false, false, false, steps, |name| {
            env.iter().find(|(key, _)| *key == name).map(|(_, value)| value.to_string())
        })
    }

    #[test]
    fn nemochonk_flags_parse_and_need_nemochonk() {
        let list = args(&["--fp8-gdp", "--drafter-dir", "/d", "--other"]);
        let mut flags = NemoChonkFlags::default();
        let mut i = 0;
        assert!(flags.parse_flag(&list, &mut i).unwrap());
        i += 1;
        assert!(flags.parse_flag(&list, &mut i).unwrap());
        assert_eq!(i, 2);
        i += 1;
        assert!(!flags.parse_flag(&list, &mut i).unwrap());
        assert_eq!(
            flags,
            NemoChonkFlags {
                fp8_gdp: true,
                fp8_lm_head: None,
                drafter_dir: Some("/d".into())
            }
        );
        assert!(flags.check_model(true).is_ok());
        assert_eq!(flags.check_model(false).unwrap_err(), "--fp8-gdp requires NemoChonk");
        flags.fp8_gdp = false;
        assert_eq!(flags.check_model(false).unwrap_err(), "--drafter-dir requires NemoChonk");
        assert!(NemoChonkFlags::default().check_model(false).is_ok());
    }

    #[test]
    fn fp8_lm_head_flags_parse_reject_and_resolve() {
        let mut flags = NemoChonkFlags::default();
        let on = args(&["--fp8-lm-head", "--other"]);
        let mut i = 0;
        assert!(flags.parse_flag(&on, &mut i).unwrap());
        assert_eq!(flags.fp8_lm_head, Some(true));
        i += 1;
        assert!(!flags.parse_flag(&on, &mut i).unwrap());
        assert!(flags.check_model(true).is_ok());
        assert_eq!(flags.check_model(false).unwrap_err(), "--fp8-lm-head requires NemoChonk");

        let mut flags = NemoChonkFlags::default();
        let off = args(&["--no-fp8-lm-head"]);
        let mut i = 0;
        assert!(flags.parse_flag(&off, &mut i).unwrap());
        assert_eq!(flags.fp8_lm_head, Some(false));
        assert_eq!(
            flags.check_model(false).unwrap_err(),
            "--no-fp8-lm-head requires NemoChonk"
        );

        // Last flag wins when both are given.
        let both = args(&["--fp8-lm-head", "--no-fp8-lm-head"]);
        let mut flags = NemoChonkFlags::default();
        let mut i = 0;
        assert!(flags.parse_flag(&both, &mut i).unwrap());
        i += 1;
        assert!(flags.parse_flag(&both, &mut i).unwrap());
        assert_eq!(flags.fp8_lm_head, Some(false));

        assert!(resolve_fp8_lm_head(Some(true), ExecMode::Exact, false, Some("0")));
        assert!(!resolve_fp8_lm_head(Some(false), ExecMode::Fast, true, Some("1")));
        assert!(resolve_fp8_lm_head(None, ExecMode::Exact, false, Some("1")));
        assert!(!resolve_fp8_lm_head(None, ExecMode::Fast, true, Some("0")));
        assert!(resolve_fp8_lm_head(None, ExecMode::Fast, true, None));
        assert!(!resolve_fp8_lm_head(None, ExecMode::Fast, false, None));
        assert!(!resolve_fp8_lm_head(None, ExecMode::Exact, true, None));
        assert!(!resolve_fp8_lm_head(None, ExecMode::Exact, false, None));
        // Explicit flag beats env; env beats auto.
        assert!(!resolve_fp8_lm_head(Some(false), ExecMode::Fast, true, Some("1")));
        assert!(resolve_fp8_lm_head(None, ExecMode::Exact, false, Some("1")));

        let modes = resolve(
            &NemoChonkFlags { fp8_lm_head: Some(true), ..Default::default() },
            crate::DrafterChoice::Auto,
            None,
            &[],
        )
        .unwrap();
        assert!(modes.fp8_lm_head);
        let modes = resolve(
            &NemoChonkFlags::default(),
            crate::DrafterChoice::Auto,
            None,
            &[("BARE_NEMOCHONK_FP8_LM_HEAD", "1")],
        )
        .unwrap();
        assert!(modes.fp8_lm_head);

        let error = crate::nemochonk_chat(&args(&["other", "--fp8-lm-head"])).unwrap_err();
        assert!(error.starts_with("--fp8-lm-head requires NemoChonk"), "{error}");
        let error = crate::nemochonk_chat(&args(&["other", "--no-fp8-lm-head"])).unwrap_err();
        assert!(error.starts_with("--no-fp8-lm-head requires NemoChonk"), "{error}");
    }

    #[test]
    fn drafter_selection_resolves_to_one_drafter() {
        use crate::DrafterChoice::{Auto, Dflash2};
        let dir = drafter_dir("select");
        let path = dir.to_str().unwrap();
        let none = NemoChonkFlags::default();
        let with_dir = NemoChonkFlags { drafter_dir: Some(dir.clone()), ..none.clone() };
        let env = [(DFLASH2_DIR_ENV, path), (DFLASH2_STEPS_ENV, "15")];

        // The environment alone selects nothing.
        let auto = resolve(&none, Auto, None, &env).unwrap();
        assert_eq!(auto, NemoChonkModes { use_mtp: true, ..Default::default() });
        let off = resolve(&none, Dflash2(Some("none".into())), None, &env).unwrap();
        assert_eq!(off, NemoChonkModes::default());
        assert!(resolve(&none, Dflash2(Some("mtp".into())), None, &env).unwrap().use_mtp);

        for (flags, choice, env, steps) in [
            (&none, Dflash2(Some(dir.clone())), &[][..], None),
            (&with_dir, Dflash2(None), &[][..], None),
            (&none, Dflash2(None), &env[..], Some(15)),
        ] {
            let modes = resolve(flags, choice, None, env).unwrap();
            assert_eq!(modes.dflash2_dir.as_deref(), Some(dir.as_path()));
            assert!(!modes.use_mtp);
            assert_eq!(modes.dflash2_steps, steps);
        }

        let error = resolve(&none, Dflash2(None), None, &[]).unwrap_err();
        assert!(error.contains("--drafter-dir") && error.contains(DFLASH2_DIR_ENV), "{error}");
        assert!(resolve(&with_dir, Auto, None, &[]).is_err());
        assert!(resolve(&none, Dflash2(Some("/no/such/drafter".into())), None, &[]).is_err());
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn draft_steps_set_the_dflash2_block() {
        use crate::DrafterChoice::{Auto, Dflash2};
        let dir = drafter_dir("steps");
        let none = NemoChonkFlags::default();
        let choice = Dflash2(Some(dir.clone()));
        for (steps, env, block) in [
            (None, None, None),
            (Some(7), None, Some(8)),
            (Some(8), None, Some(9)),
            (Some(15), None, Some(16)),
            (None, Some("7"), Some(8)),
            (None, Some("15"), Some(16)),
            (None, Some(""), None),
            // The flag wins.
            (Some(7), Some("15"), Some(8)),
        ] {
            let env: Vec<_> = env.map(|value| (DFLASH2_STEPS_ENV, value)).into_iter().collect();
            let mut modes = resolve(&none, choice.clone(), steps, &env).unwrap();
            let mut opts = NemoChonkCliOptions::default();
            // EXACT allows no more than what verifies bit for bit, wherever the number is from.
            opts.set_modes(modes.clone());
            let exact = opts.engine_options(64);
            assert_eq!(exact.is_ok(), block.is_none_or(|b| b <= 8), "{steps:?} {env:?}");
            if let Err(error) = exact {
                assert!(error.contains("--mode fast"), "{error}");
                assert!(set_chat_modes(modes.clone()).is_err());
            }
            modes.exec_mode = ExecMode::Fast;
            opts.set_modes(modes);
            let engine = opts.engine_options(64).unwrap();
            assert_eq!(engine.dflash2_active_block_size, block, "{steps:?} {env:?}");
            assert_eq!(engine.dflash2_dir.as_deref(), Some(dir.as_path()));
            assert!(!engine.load_mtp);
        }
        for bad in ["0", "16", "x"] {
            assert!(resolve(&none, choice.clone(), None, &[(DFLASH2_STEPS_ENV, bad)]).is_err());
        }
        assert!(resolve(&none, Auto, Some(7), &[]).is_ok());
        assert!(resolve(&none, Auto, Some(8), &[]).is_err());
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn modes_reach_the_engine_and_default_to_exact() {
        let engine = NemoChonkCliOptions::default().engine_options(64).unwrap();
        assert!(!engine.cuda.fp8_trunk && !engine.cuda.fp8_gdp && !engine.cuda.fast_indexer);
        assert!(!engine.cuda.fast_prefill && !engine.cuda.fp8_lm_head);
        assert!(engine.codrafter.is_none() && engine.dflash2_dir.is_none());
        assert!(engine.dflash2_active_block_size.is_none() && engine.load_mtp);

        let mut opts = NemoChonkCliOptions::default();
        opts.set_modes(NemoChonkModes {
            fp8_trunk: true,
            fp8_gdp: true,
            codrafter: true,
            ..Default::default()
        });
        let engine = opts.engine_options_with_env(64, |_| None).unwrap();
        assert!(engine.cuda.fp8_trunk && engine.cuda.fp8_gdp && !engine.load_mtp);
        assert_eq!(
            engine.codrafter,
            Some(NemoChonkCoDrafterConfig::serve_default())
        );
    }

    #[test]
    fn codrafter_flag_uses_serve_defaults_and_env_overrides() {
        let opts = NemoChonkCliOptions {
            codrafter: true,
            ..Default::default()
        };
        let engine = opts.engine_options_with_env(64, |_| None).unwrap();
        let config = engine.codrafter.expect("--codrafter builds a config");
        assert_eq!(config, NemoChonkCoDrafterConfig::serve_default());
        assert_eq!(
            (
                config.min_match_len,
                config.min_draft_len,
                config.adaptive_backoff
            ),
            (5, 3, true)
        );

        let engine = opts
            .engine_options_with_env(64, |name| match name {
                CODRAFTER_MIN_MATCH_ENV => Some("8".into()),
                CODRAFTER_MIN_DRAFT_ENV => Some("4".into()),
                CODRAFTER_ADAPTIVE_ENV => Some("0".into()),
                _ => None,
            })
            .unwrap();
        let config = engine.codrafter.unwrap();
        assert_eq!(
            (
                config.min_match_len,
                config.min_draft_len,
                config.adaptive_backoff
            ),
            (8, 4, false)
        );

        for (name, value) in [
            (CODRAFTER_ADAPTIVE_ENV, "false"),
            (CODRAFTER_ADAPTIVE_ENV, "1"),
            (CODRAFTER_ADAPTIVE_ENV, "true"),
        ] {
            let engine = opts
                .engine_options_with_env(64, |key| (key == name).then(|| value.to_string()))
                .unwrap();
            let want = matches!(value, "1" | "true");
            assert_eq!(engine.codrafter.unwrap().adaptive_backoff, want, "{value}");
        }

        for (name, value, needle) in [
            (CODRAFTER_MIN_MATCH_ENV, "1", "2..=16"),
            (CODRAFTER_MIN_MATCH_ENV, "17", "2..=16"),
            (CODRAFTER_MIN_MATCH_ENV, "x", "2..=16"),
            (CODRAFTER_MIN_DRAFT_ENV, "0", "1..=7"),
            (CODRAFTER_MIN_DRAFT_ENV, "8", "1..=7"),
            (CODRAFTER_ADAPTIVE_ENV, "yes", "0, 1, true, or false"),
        ] {
            let error = match opts
                .engine_options_with_env(64, |key| (key == name).then(|| value.to_string()))
            {
                Err(error) => error,
                Ok(_) => panic!("{name}={value} should be rejected"),
            };
            assert!(error.contains(name), "{error}");
            assert!(error.contains(needle), "{error}");
            assert!(error.contains(&format!("{value:?}")), "{error}");
        }

        // Overrides apply only when --codrafter is on.
        let off = NemoChonkCliOptions::default()
            .engine_options_with_env(64, |_| Some("nope".into()))
            .unwrap();
        assert!(off.codrafter.is_none());
    }

    #[test]
    fn chat_arguments_become_modes_and_a_drafter_chat_knows() {
        let drafter = drafter_dir("chat");
        let model = std::env::temp_dir().join(format!("bare-nemochonk-model-{}", std::process::id()));
        std::fs::create_dir_all(&model).unwrap();
        std::fs::write(
            model.join("params.json"),
            r#"{"hybrid_layer_pattern":"M-","gdp":{},"residual":{"wide_residual":{}}}"#,
        )
        .unwrap();
        let (dir, d2) = (model.to_str().unwrap(), drafter.to_str().unwrap());
        assert_eq!(
            bare_model::model_engine::ModelKind::detect(&model).unwrap(),
            bare_model::model_engine::ModelKind::NemoChonk
        );

        let all = args(&[
            dir, "--system", "--codrafter", "--fp8-trunk", "--fp8-gdp", "--codrafter",
            "--drafter", "dflash2", "--drafter-dir", d2, "--draft-steps", "15",
            "--max-seq-len", "4096",
        ]);
        let (rest, modes) = crate::nemochonk_chat(&all).unwrap().unwrap();
        assert_eq!(
            rest,
            args(&[
                dir, "--system", "--codrafter", "--fp8-trunk", "--max-seq-len", "4096",
                "--drafter", "none",
            ])
        );
        assert_eq!(
            modes,
            NemoChonkModes {
                exec_mode: ExecMode::Exact,
                fp8_trunk: true,
                fp8_gdp: true,
                fp8_lm_head: false,
                use_mtp: false,
                codrafter: true,
                dflash2_dir: Some(drafter.clone()),
                dflash2_steps: Some(15),
            }
        );

        for (flags, drafter) in [
            (&[][..], "mtp"),
            (&["--no-mtp"], "none"),
            (&["--drafter", "none"], "none"),
            (&["--drafter", "mtp"], "mtp"),
            (&["--no-mtp", "--drafter", "mtp"], "none"),
            (&["--drafter", d2, "--no-mtp"], "none"),
            (&["--no-mtp", "--drafter", d2], "none"),
        ] {
            let list = args(&[&[dir], flags].concat());
            let (rest, modes) = crate::nemochonk_chat(&list).unwrap().unwrap();
            assert_eq!(rest, args(&[dir, "--drafter", drafter]), "{flags:?}");
            assert_eq!(modes.dflash2_dir.is_some(), flags.contains(&d2), "{flags:?}");
        }

        // `chat_cli` gets the mode as well.
        let list = args(&[dir, "--mode", "fast"]);
        let (rest, modes) = crate::nemochonk_chat(&list).unwrap().unwrap();
        assert_eq!(rest, args(&[dir, "--mode", "fast", "--drafter", "mtp"]));
        assert_eq!(modes.exec_mode, ExecMode::Fast);

        assert!(crate::nemochonk_chat(&args(&["--no-stats"])).unwrap().is_none());
        assert!(crate::nemochonk_chat(&args(&["--url", "http://h", dir])).unwrap().is_none());
        let error = crate::nemochonk_chat(&args(&["other", "--fp8-gdp"])).unwrap_err();
        assert!(error.starts_with("--fp8-gdp requires NemoChonk"), "{error}");
        std::fs::remove_dir_all(model).unwrap();
        std::fs::remove_dir_all(drafter).unwrap();
    }

    #[test]
    fn codrafter_is_allowed_for_nemochonk_only_beside_muse_glimmer() {
        use bare_model::model_engine::ModelKind;
        assert!(crate::check_codrafter(true, ModelKind::NemoChonk).is_ok());
        assert!(crate::check_codrafter(true, ModelKind::MuseGlimmer).is_ok());
        assert!(crate::check_codrafter(true, ModelKind::Qwen4Moe).is_err());
        assert!(crate::check_model_flags(ModelKind::NemoChonk, 15, None).is_ok());
        assert!(crate::check_model_flags(ModelKind::Qwen4Moe, 15, None).is_err());
    }

    /// `run`, `bench`, `serve` and `chat` all build their options from these modes.
    #[test]
    fn nemochonk_mode_flag_reaches_the_engine_and_the_label() {
        use crate::DrafterChoice::Auto;
        for (list, fast, lm_head, label) in [
            (&[][..], false, false, "mode=exact; dense=fp8-trunk+fp8-gdp; reordered-ops=none"),
            (&["--mode", "exact"], false, false, "mode=exact; dense=fp8-trunk+fp8-gdp; reordered-ops=none"),
            (&["--mode", "exact", "--fp8-lm-head"], false, true, "mode=exact; dense=fp8-trunk+fp8-gdp; reordered-ops=none"),
            // FAST with an FP8 trunk turns the FP8 LM head on by itself.
            (&["--mode", "fast"], true, true, "mode=fast; dense=fp8-trunk+fp8-gdp; reordered-ops=dsa-indexer-tc,mxfp8-w8a8-mma,mxfp4-w4a4-moe,dsa-mqa-fast,mxfp8-lm-head"),
            (&["--mode", "fast", "--no-fp8-lm-head"], true, false, "mode=fast; dense=fp8-trunk+fp8-gdp; reordered-ops=dsa-indexer-tc,mxfp8-w8a8-mma,mxfp4-w4a4-moe,dsa-mqa-fast"),
        ] {
            // As `serve` and `chat` parse them.
            let list = args(&[&["--fp8-trunk", "--fp8-gdp"], list].concat());
            let mut engine = crate::EngineOptions::default();
            let mut i = 0;
            while i < list.len() {
                assert!(engine.parse_flag(&list, &mut i).unwrap(), "{list:?}");
                i += 1;
            }
            let modes = engine.nemochonk_modes().unwrap();
            // As `run` and `bench` do.
            let flags = NemoChonkFlags {
                fp8_gdp: true,
                fp8_lm_head: match list.last().map(String::as_str) {
                    Some("--fp8-lm-head") => Some(true),
                    Some("--no-fp8-lm-head") => Some(false),
                    _ => None,
                },
                ..Default::default()
            };
            let direct = crate::nemochonk_modes(
                engine.exec_mode, &flags, &Auto, false, true, false, crate::DRAFT_STEPS_AUTO,
            );
            assert_eq!(direct.unwrap(), modes);
            assert_eq!(modes.execution_label(), label);
            let mut opts = NemoChonkCliOptions::default();
            opts.set_modes(modes);
            let cuda = opts.engine_options(64).unwrap().cuda;
            assert_eq!((cuda.fast_indexer, cuda.fast_prefill), (fast, fast), "{list:?}");
            assert_eq!(cuda.fp8_lm_head, lm_head, "{list:?}");
        }
        assert_eq!(
            NemoChonkModes::default().execution_label(),
            "mode=exact; dense=bf16; reordered-ops=none"
        );
        let active = |exec_mode, fp8_lm_head| ActiveModes {
            exec_mode,
            fp8_trunk: false,
            fp8_gdp: false,
            fp8_lm_head,
            codrafter: false,
            mtp: true,
            dflash2: false,
        };
        let exact = active(ExecMode::Exact, false);
        assert_eq!(
            exact.execution_json(),
            serde_json::json!({
                "mode": "exact", "dense": "bf16", "reordered_ops": [],
                "label": "mode=exact; dense=bf16; reordered-ops=none",
            })
        );
        assert_eq!(
            active(ExecMode::Fast, false).execution_json(),
            serde_json::json!({
                "mode": "fast", "dense": "bf16", "reordered_ops": ["dsa-indexer-tc", "mxfp8-w8a8-mma", "mxfp4-w4a4-moe", "dsa-mqa-fast"],
                "label": "mode=fast; dense=bf16; reordered-ops=dsa-indexer-tc,mxfp8-w8a8-mma,mxfp4-w4a4-moe,dsa-mqa-fast",
            })
        );
        assert_eq!(
            active(ExecMode::Fast, true).execution_json(),
            serde_json::json!({
                "mode": "fast", "dense": "bf16", "reordered_ops": ["dsa-indexer-tc", "mxfp8-w8a8-mma", "mxfp4-w4a4-moe", "dsa-mqa-fast", "mxfp8-lm-head"],
                "label": "mode=fast; dense=bf16; reordered-ops=dsa-indexer-tc,mxfp8-w8a8-mma,mxfp4-w4a4-moe,dsa-mqa-fast,mxfp8-lm-head",
            })
        );
        assert_eq!(active(ExecMode::Exact, true).execution_json(), exact.execution_json());
    }

    #[test]
    fn stats_report_every_mode_and_drafter() {
        let rounds = |drafted_tokens, accepted_tokens, rounds| NemoChonkMtpStats {
            drafted_tokens,
            accepted_tokens,
            rounds,
        };
        let one = SpecStats {
            mtp: rounds(3, 1, 1),
            dflash2: rounds(14, 5, 2),
            codrafter: NemoChonkCoDrafterStats {
                queries: 9,
                hits: 2,
                drafted_tokens: 8,
                accepted_tokens: 6,
            },
        };
        assert_eq!(one.plus(one).since(one), one);
        assert_eq!(one.total(), rounds(25, 12, 5));
        let modes = ActiveModes {
            exec_mode: ExecMode::Exact,
            fp8_trunk: true,
            fp8_gdp: false,
            fp8_lm_head: true,
            codrafter: true,
            mtp: false,
            dflash2: true,
        };
        let json = Value::Object(modes.stats_json(one));
        assert_eq!(
            json,
            serde_json::json!({
                "fp8_trunk": true, "fp8_gdp": false, "fp8_lm_head": true, "codrafter": true,
                "drafter_kind": "dflash2", "dflash2_mean_accepted": 2.5,
                "codrafter_hits": 2, "codrafter_accepted": 6,
            })
        );
        let summary = modes.summary(one);
        for field in json.as_object().unwrap().keys() {
            assert!(summary.contains(&format!("{field}=")), "{field}: {summary}");
        }
    }

    #[test]
    fn parse_prompt_ids_accepts_valid_and_whitespace() {
        assert_eq!(
            parse_prompt_ids("1,3,19227,4").unwrap(),
            vec![1, 3, 19227, 4]
        );
        assert_eq!(
            parse_prompt_ids(" 1, 3 , 19227, 4 ").unwrap(),
            vec![1, 3, 19227, 4]
        );
    }

    #[test]
    fn parse_prompt_ids_rejects_empty_and_malformed() {
        assert!(parse_prompt_ids("").is_err());
        assert!(parse_prompt_ids("   ").is_err());
        assert!(parse_prompt_ids("1,,2").is_err());
        assert!(parse_prompt_ids("1,abc,3").is_err());
        assert!(parse_prompt_ids("1,99999999999999999").is_err());
        assert!(parse_prompt_ids("0").is_err());
        assert!(parse_prompt_ids("1,0,3").is_err());
    }

    #[test]
    fn shortlist_sizing_caps_real_vocab_and_skips_tiny() {
        assert_eq!(DEFAULT_NEMOCHONK_SHORTLIST, 65_536);
        assert_eq!(
            nemochonk_shortlist_cap(131_072, None, false, false),
            Some(DEFAULT_NEMOCHONK_SHORTLIST)
        );
        assert_eq!(
            nemochonk_shortlist_cap(131_072, Some(8_192), false, false),
            Some(8_192)
        );
        assert_eq!(nemochonk_shortlist_cap(131_072, None, true, false), None);
        assert_eq!(nemochonk_shortlist_cap(131_072, None, false, true), None);
        assert_eq!(nemochonk_shortlist_cap(512, None, false, false), None);
        assert_eq!(
            nemochonk_shortlist_cap(NEMOCHONK_SHORTLIST_VOCAB_GATE, None, false, false),
            None
        );
        assert_eq!(
            nemochonk_shortlist_cap(NEMOCHONK_SHORTLIST_VOCAB_GATE + 1, None, false, false),
            None
        );
        assert_eq!(
            nemochonk_shortlist_cap(DEFAULT_NEMOCHONK_SHORTLIST + 1, None, false, false),
            Some(DEFAULT_NEMOCHONK_SHORTLIST)
        );
        assert_eq!(nemochonk_shortlist_cap(131_072, Some(131_072), false, false), None);
        assert_eq!(nemochonk_shortlist_cap(131_072, Some(0), false, false), None);
    }

    #[test]
    fn mtp_head_mode_prefers_q4_by_default_and_honors_overrides() {
        assert_eq!(
            nemochonk_mtp_head_mode(262_144, None, false, false, true),
            MtpDraftHeadMode::FullQ4
        );
        assert_eq!(
            nemochonk_mtp_head_mode(262_144, None, false, false, false),
            MtpDraftHeadMode::ShortlistBf16(DEFAULT_NEMOCHONK_SHORTLIST)
        );
        assert_eq!(
            nemochonk_mtp_head_mode(262_144, Some(32_768), false, false, true),
            MtpDraftHeadMode::ShortlistBf16(32_768)
        );
        assert_eq!(
            nemochonk_mtp_head_mode(262_144, None, true, false, true),
            MtpDraftHeadMode::FullBf16
        );
        assert_eq!(
            nemochonk_mtp_head_mode(262_144, None, false, true, true),
            MtpDraftHeadMode::FullBf16
        );
        assert_eq!(
            nemochonk_mtp_head_mode(NEMOCHONK_SHORTLIST_VOCAB_GATE, None, false, false, true),
            MtpDraftHeadMode::FullBf16
        );
    }

    #[test]
    fn first_step_top20_logits_rank_descending() {
        let logits = [0.1, 3.5, -1.0, 3.5, 2.0];
        let top = top_k_logits(&logits, 5, 3);
        assert_eq!(top, vec![(1, 3.5), (3, 3.5), (4, 2.0)]);
        let stats = NemoChonkMtpStats {
            drafted_tokens: 9,
            accepted_tokens: 6,
            rounds: 3,
        };
        assert_eq!(stats.mean_accepted_per_round(), 2.0);
        assert!(format_mtp_stats(stats).contains("mean accepted/round 2.00"));
    }

    /// Every byte `b` as token `40 + b`, then `hi`, `fn` and `{}`, and the control tokens.
    pub(crate) fn tiny_tokenizer() -> TekkenTokenizer {
        const B64: &[u8; 64] =
            b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
        let b64_byte = |b: u8| {
            let a = (b >> 2) as usize;
            let c = ((b & 0x03) << 4) as usize;
            format!("{}{}==", B64[a] as char, B64[c] as char)
        };
        let mut vocab: Vec<String> = (0u8..=255)
            .map(|b| {
                format!(
                    r#"{{"rank":{b},"token_bytes":"{}","token_str":null}}"#,
                    b64_byte(b)
                )
            })
            .collect();
        vocab.push(r#"{"rank":256,"token_bytes":"aGk=","token_str":"hi"}"#.into());
        vocab.push(r#"{"rank":257,"token_bytes":"Zm4=","token_str":"fn"}"#.into());
        vocab.push(r#"{"rank":258,"token_bytes":"e30=","token_str":"{}"}"#.into());
        let json = format!(
            r#"{{
              "config": {{
                "pattern": {pattern},
                "num_vocab_tokens": 299,
                "default_num_special_tokens": 40,
                "version": "v15"
              }},
              "special_tokens": [
                {{"rank": 0, "token_str": "<unk>", "is_control": true}},
                {{"rank": 1, "token_str": "<s>", "is_control": true}},
                {{"rank": 2, "token_str": "</s>", "is_control": true}},
                {{"rank": 9, "token_str": "[TOOL_CALLS]", "is_control": true}},
                {{"rank": 32, "token_str": "[ARGS]", "is_control": true}},
                {{"rank": 34, "token_str": "[THINK]", "is_control": true}},
                {{"rank": 35, "token_str": "[/THINK]", "is_control": true}}
              ],
              "vocab": [{vocab}]
            }}"#,
            pattern = serde_json::to_string(bare_model::tekken::TEKKEN_V15_PATTERN).unwrap(),
            vocab = vocab.join(","),
        );
        TekkenTokenizer::from_json(&json).unwrap()
    }

    #[test]
    fn decode_output_token_tells_controls_from_text_and_skips_eos() {
        let tok = tiny_tokenizer();
        let mut decoder = TekkenStreamDecoder::new();
        let mut parser = NemoChonkStreamParser::new();
        let mut events = Vec::new();
        let mut decode = |id| decode_output_token(&mut decoder, &tok, id).unwrap();
        assert_eq!(decode(1), OutputPiece::default());
        for id in [34u32, 40 + 256, 35, 9, 40 + 257, 32, 40 + 258] {
            let piece = decode(id);
            assert_eq!(piece.control.is_some(), id < 40);
            events.extend(parser.push(&piece.text));
            if let Some(control) = piece.control {
                parser.control(control);
            }
        }
        assert_eq!(decode(2), OutputPiece::default());
        // The same letters as ordinary tokens are text.
        let spelled: String = "[THINK]".bytes().map(|b| decode(40 + u32::from(b)).text).collect();
        assert_eq!(spelled, "[THINK]");
        assert_eq!(
            events,
            vec![
                NemoChonkStreamEvent::Reasoning("hi".into()),
                NemoChonkStreamEvent::ToolCall {
                    name: "fn".into(),
                    arguments: "{}".into(),
                },
            ]
        );
    }

    fn tools(names: &[&str]) -> Vec<ChatValue> {
        let tool = |name| json!({"type": "function", "function": {"name": name}});
        chat_values(&names.iter().map(tool).collect::<Vec<_>>()).unwrap()
    }

    fn names(tools: &Option<Vec<ChatValue>>) -> Vec<&str> {
        let name = |tool| field_str(chat_field(tool, "function").unwrap(), "name").unwrap();
        tools.iter().flatten().map(name).collect()
    }

    fn chat_params(tool_choice: Value) -> GenerateParams {
        let tool = |name| json!({"type": "function", "function": {"name": name}});
        GenerateParams {
            is_chat: true,
            tools: Some(vec![tool("read"), tool("write")]),
            tool_choice: Some(tool_choice),
            ..GenerateParams::default()
        }
    }

    #[test]
    fn tool_choice_selects_the_tools_of_the_prompt() {
        let named = |name| json!({"type": "function", "function": {"name": name}});
        for (choice, want) in [
            (json!(null), Ok(vec!["read", "write"])),
            (json!("auto"), Ok(vec!["read", "write"])),
            (json!({"type": "auto"}), Ok(vec!["read", "write"])),
            (json!("none"), Ok(vec![])),
            (json!({"type": "none"}), Ok(vec![])),
            (named("write"), Ok(vec!["write"])),
            (json!({"type": "tool", "name": "write"}), Ok(vec!["write"])),
            (named("other"), Err("undeclared tool \"other\"")),
            (json!({"type": "function"}), Err("names no tool")),
            (json!("required"), Err("cannot force")),
            (json!({"type": "required"}), Err("cannot force")),
            (json!({"type": "any"}), Err("cannot force")),
            (json!("maybe"), Err("unsupported")),
            (json!(7), Err("unsupported")),
        ] {
            let mut params = chat_params(choice.clone());
            let wire = WireChat {
                messages_json: "[]".into(),
                tools_json: Some(serde_json::to_string(&params.tools).unwrap()),
            };
            for wire in [None, Some(&wire)] {
                match (tools_from_params(&params, wire), &want) {
                    (Ok(tools), Ok(want)) => assert_eq!(names(&tools), *want, "{choice}"),
                    (Err(error), Err(want)) => assert!(error.contains(want), "{error}"),
                    (got, _) => panic!("{choice}: {got:?}"),
                }
            }
            // The server answers 400 to what this refuses.
            assert_eq!(request_validator()(&mut params).is_ok(), want.is_ok(), "{choice}");
        }
    }

    #[test]
    fn wire_tools_and_calls_keep_their_key_order() {
        let arguments = r#"{"path": "a", "content": {"z": 1, "b": 2}}"#;
        let quoted = serde_json::to_string(arguments).unwrap();
        let wire = WireChat {
            messages_json: format!(
                r#"[{{"role":"assistant","content":null,"tool_calls":[{{"id":"1","type":"function",
                "function":{{"name":"write","arguments":{quoted}}}}}]}},
                {{"role":"assistant","content":[{{"type":"tool_use","name":"write","input":{arguments}}}]}}]"#
            ),
            tools_json: Some(r#"[{"type": "function", "function": {"name": "w", "a": 1}}]"#.into()),
        };
        let params = GenerateParams::default();
        let chat = chat_messages_from_wire(&messages_from_params(&params, Some(&wire)).unwrap());
        for message in chat.unwrap() {
            let NemoChonkChatMessage::Assistant { tool_calls, .. } = message else {
                panic!("expected assistant");
            };
            assert_eq!(dumps_python(&tool_calls[0].arguments), arguments);
        }
        let tools = tools_from_params(&params, Some(&wire)).unwrap().unwrap();
        assert_eq!(format!("[{}]", dumps_python(&tools[0])), wire.tools_json.unwrap());
    }

    enum Part {
        Text(&'static str),
        Token(NemoChonkControl),
    }
    use NemoChonkControl::{Args, EndThink, Think, ToolCalls};
    use Part::{Text, Token};

    /// Feeds one token per part, then ends the answer unless it ended before.
    fn answer(params: &GenerateParams, parts: &[Part], tail: &str) -> (OutputStream, Vec<StreamEvent>) {
        let mut output = OutputStream::new(params);
        let mut events = Vec::new();
        let mut emit = |event| {
            events.push(event);
            true
        };
        for part in parts {
            let piece = match part {
                Text(text) => OutputPiece { text: (*text).into(), control: None },
                Token(control) => OutputPiece { text: String::new(), control: Some(*control) },
            };
            if output.push(piece, &mut emit) != OutputFlow::Continue {
                break;
            }
        }
        output.finish(tail.into(), &mut emit);
        (output, events)
    }

    fn content(events: &[StreamEvent]) -> String {
        let text = |event: &StreamEvent| match event {
            StreamEvent::Content(text) => Some(text.clone()),
            _ => None,
        };
        events.iter().filter_map(text).collect()
    }

    fn with_stop(is_chat: bool, stop: &str) -> GenerateParams {
        GenerateParams { is_chat, stop: vec!["unused".into(), stop.into()], ..Default::default() }
    }

    #[test]
    fn stop_strings_end_the_content_and_never_leak() {
        for is_chat in [false, true] {
            let params = with_stop(is_chat, "STOP");
            // Across tokens, and in the middle of one.
            for parts in [&[Text("ab"), Text("S"), Text("TO"), Text("P")][..], &[Text("abSTOPcd")]] {
                let (output, events) = answer(&params, parts, "never");
                assert_eq!(content(&events), "ab");
                assert_eq!(output.stop_sequence().as_deref(), Some("STOP"));
                assert_eq!(output.finish_reason(false), "stop");
            }
            // The start of one is held back, but not lost.
            let (output, events) = answer(&params, &[Text("abST")], "");
            assert_eq!(content(&events), "abST");
            assert_eq!(events.len(), 2);
            assert_eq!((output.stop_sequence(), output.finish_reason(false)), (None, "length"));
            // The last bytes of the decoder count too.
            let (output, events) = answer(&params, &[Text("abSTO")], "P");
            assert_eq!((content(&events).as_str(), output.finish_reason(false)), ("ab", "stop"));
        }
    }

    #[test]
    fn stop_strings_apply_to_visible_content_only() {
        let call = [
            Token(Think), Text("STOP"), Token(EndThink), Text("ST"), Token(ToolCalls),
            Text("f"), Token(Args), Text("{\"a\": \"STOP\"}"),
        ];
        let (output, events) = answer(&with_stop(true, "STOP"), &call, "");
        assert_eq!(content(&events), "ST");
        let reasoning = |e: &StreamEvent| matches!(e, StreamEvent::Reasoning(t) if t == "STOP");
        assert!(events.iter().any(reasoning));
        // What was held comes before the call.
        assert!(matches!(events.last(), Some(StreamEvent::ToolCall { .. })));
        assert_eq!((output.stop_sequence(), output.finish_reason(true)), (None, "tool_calls"));
    }

    #[test]
    fn finish_reason_needs_a_whole_call_an_eos_or_a_stop() {
        let auto = chat_params(json!("auto"));
        let cut = [Token(ToolCalls), Text("read"), Token(Args), Text("{\"path\":")];
        let (output, events) = answer(&auto, &cut, "");
        assert!(events.is_empty(), "{events:?}");
        assert_eq!(output.finish_reason(false), "length");
        assert_eq!(output.finish_reason(true), "stop");

        // With tools ruled out, a call is neither a call nor text.
        let whole = [Text("a"), Token(ToolCalls), Text("read"), Token(Args), Text("{}")];
        let (output, events) = answer(&chat_params(json!("none")), &whole, "");
        assert_eq!((content(&events).as_str(), events.len()), ("a", 1));
        assert_eq!(output.finish_reason(true), "stop");
        assert_eq!(answer(&auto, &whole, "").0.finish_reason(true), "tool_calls");
    }

    #[test]
    fn reasoning_tokens_count_ids_not_pieces() {
        let params = GenerateParams { is_chat: true, ..Default::default() };
        // The second token of the thought completes no text.
        let parts = [Token(Think), Text("a"), Text(""), Text("b"), Token(EndThink), Text("c")];
        let (output, events) = answer(&params, &parts, "");
        assert_eq!(output.reasoning_tokens(), Some(5));
        let counts: Vec<_> = events
            .iter()
            .filter_map(|e| match e {
                StreamEvent::ReasoningTokens(n) => Some(*n),
                _ => None,
            })
            .collect();
        assert_eq!(counts, [1, 2, 3, 4, 5]);
        assert_eq!(answer(&with_stop(false, "x"), &parts, "").0.reasoning_tokens(), None);
    }

    #[test]
    fn a_lost_client_cancels_the_answer() {
        let mut output = OutputStream::new(&GenerateParams::default());
        let piece = OutputPiece { text: "a".into(), control: None };
        assert_eq!(output.push(piece, &mut |_| false), OutputFlow::Cancelled);
        output.finish("b".into(), &mut |_| panic!("no one listens"));
        assert_eq!(output.finish_reason(true), "cancelled");
    }

    #[test]
    fn structured_vocabulary_is_built_once_and_errors_surface() {
        let mut slot = None;
        assert!(cached_vocabulary(&mut slot, || Err("broken".into())).is_err());
        assert!(slot.is_none());
        let tok = tiny_tokenizer();
        assert!(cached_vocabulary(&mut slot, || TokenVocabulary::from_tekken(&tok)).is_ok());
        assert!(cached_vocabulary(&mut slot, || panic!("built twice")).is_ok());
    }

    #[test]
    fn sys_snap_len_aligns_down_to_a_page() {
        assert_eq!(sys_snap_len(0), 0);
        assert_eq!(sys_snap_len(63), 0);
        assert_eq!(sys_snap_len(64), 64);
        assert_eq!(sys_snap_len(255), 192);
        assert_eq!(sys_snap_len(256), 256);
        assert_eq!(sys_snap_len(319), 256);
        assert_eq!(sys_snap_len(320), 320);
    }

    #[test]
    fn sys_snap_skips_short_or_complete_prefixes() {
        assert!(!should_persist_sys_snap(192, 400, 0));
        assert!(!should_persist_sys_snap(256, 256, 0));
        assert!(!should_persist_sys_snap(256, 200, 0));
        assert!(!should_persist_sys_snap(256, 400, 256));
        assert!(!should_persist_sys_snap(256, 400, 300));
        assert!(should_persist_sys_snap(256, 400, 0));
        assert!(should_persist_sys_snap(256, 400, 255));
    }

    #[test]
    fn sys_snap_does_not_replace_the_turn_two_prompt_boundary() {
        // The snapshot length stays strictly inside the prompt, so the later
        // full-prompt boundary remains the Turn-2 rewind point.
        let prompt_len = 400;
        let snap = sys_snap_len(300);
        assert_eq!(snap, 256);
        assert!(should_persist_sys_snap(snap, prompt_len, 0));
        assert!(snap < prompt_len);
        let turn_two_boundary = prompt_len;
        assert_ne!(snap, turn_two_boundary);
    }

    fn cache_key(json: &[u8], effort: NemoChonkReasoningEffort) -> PrefixTokenCacheKey {
        PrefixTokenCacheKey::new(json.to_vec(), effort, None, true)
    }

    #[test]
    fn prefix_token_cache_hits_evicts_and_misses_on_one_byte() {
        let mut cache = PrefixTokenCache::default();
        let key = cache_key(br#"[{"role":"system","content":"A"}]"#, NemoChonkReasoningEffort::High);
        cache.put(key.clone(), vec![1, 2, 3]);
        assert_eq!(cache.get(&key), Some(vec![1, 2, 3]));

        let mut changed = key.json.clone();
        changed[2] ^= 1;
        let miss = PrefixTokenCacheKey::new(changed, NemoChonkReasoningEffort::High, None, true);
        assert_eq!(cache.get(&miss), None);

        let effort_miss = cache_key(&key.json, NemoChonkReasoningEffort::Low);
        assert_eq!(cache.get(&effort_miss), None);

        for i in 0..PREFIX_TOKEN_CACHE_CAP {
            let json = format!("k{i}").into_bytes();
            cache.put(
                cache_key(&json, NemoChonkReasoningEffort::High),
                vec![i as u32],
            );
        }
        assert_eq!(cache.len(), PREFIX_TOKEN_CACHE_CAP);
        assert_eq!(cache.get(&key), None);
        let newest = cache_key(
            format!("k{}", PREFIX_TOKEN_CACHE_CAP - 1).as_bytes(),
            NemoChonkReasoningEffort::High,
        );
        assert_eq!(cache.get(&newest), Some(vec![(PREFIX_TOKEN_CACHE_CAP - 1) as u32]));
    }
}
