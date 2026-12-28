//! `run` / `bench` / `serve` for Qwen3-MoE checkpoints (`model_type: "qwen3_moe"`).

use bare_model::startup::{self, Event as LoadEvent, Step};
use std::path::{Path, PathBuf};
use std::sync::{atomic::AtomicU64, Arc, Mutex};
use std::time::Instant;

use bare_cuda::{CudaContext, CudaDevice};
use bare_model::{
    find_stop_suffix, generate_stream, render_qwen_chat, BareTokenizer, PrefixPick, Qwen3MoeConfig,
    Qwen3MoeEngine, QwenPrefixCache, SamplingParams, ShardedSafetensors,
};
use bare_runtime::mem_guard::{MemoryBudget, MemoryGuard, MemoryGuardConfig, GIB, MIB};
use bare_server::{
    serve_http_with_config, GenerateParams, GenerateStats, InferenceBackend, ServeConfig, StreamEvent,
};

use bare_model::{
    prefix_cache::ssd_cache::{
        format::{quant_flags, CkptId, ExecModeWire, FormatError, GuaranteeTier, SamplerWire},
        index::{ckpt_filename, IndexError},
        inspect_v2::inspect_v2_store,
        page_state::PageMetaTable,
        sampler_bridge::{sampler_from_wire, sampler_to_wire, RestoredSampler},
        v2_store::{
            HybridPageSource, StoreError, StoreResult, V2RestoreReport, V2Selector, V2Store, V2StoreConfig,
        },
        SsdCacheConfig,
    },
    qwen3_moe::QwenSnapshot,
    qwen3_moe_v2::{invalidate_from_pos, Qwen3MoeCompatIdentity, Qwen3MoeHybridAdapter, PAGE_TOKENS},
    sampling::Rng,
    BareModelEngine, PrefixLru, PrefixStore,
};
use bare_server::checkpoints::{
    validate_checkpoint_tag, CheckpointError, CheckpointSelectorDto, CheckpointSummaryDto, CheckpointTierDto,
    RestoreCheckpointRequest, RestoreCheckpointResponse, SaveCheckpointRequest, SaveCheckpointResponse,
    VerifyCheckpointResponse,
};

pub struct QwenOpts {
    pub max_seq_len: Option<usize>,
    pub prefill_chunk: Option<usize>,
    pub exact_prefill: bool,
    /// E4M3 LM head (`--fp8-dense`).
    pub fp8_lm_head: bool,
    pub mem_cfg: MemoryGuardConfig,
}

pub struct LoadedQwen {
    ram: Option<RamSlots>,
    v2: Option<Checkpoints>,
    pub engine: Qwen3MoeEngine,
    pub tokenizer: BareTokenizer,
    pub load_ms: f64,
}

fn weights_bytes(dir: &Path) -> Result<u64, String> {
    Ok(ShardedSafetensors::open_dir(dir)?.total_file_bytes())
}

/// KV-cache-limited context for Qwen3-MoE (2 x layers x kv_dim BF16 per token).
fn plan_max_seq_len(cfg: &Qwen3MoeConfig, guard: &MemoryGuard, weights: u64, explicit: Option<usize>) -> Result<usize, String> {
    if let Some(n) = explicit {
        return Ok(n);
    }
    let budget = guard.compute_budget(weights).map_err(|e| e.to_string())?;
    let per_tok = (2 * cfg.num_hidden_layers * cfg.kv_dim() * 2) as u64;
    let usable = budget.kv_arena_bytes.saturating_sub(2 * GIB + 512 * MIB);
    let by_mem = (usable / per_tok) as usize;
    let cap = cfg.max_position_embeddings.max(2048);
    let target = by_mem.min(cap).min(32768);
    Ok([32768usize, 16384, 8192, 4096, 2048].into_iter().find(|&t| target >= t).unwrap_or(2048))
}

fn plan_prefix_cache(
    cfg: &Qwen3MoeConfig,
    budget: &MemoryBudget,
    max_seq_len: Option<usize>,
    requested_slots: Option<usize>,
) -> Result<(usize, usize), String> {
    let usable = budget.kv_arena_bytes.saturating_sub(2 * GIB + 512 * MIB);
    let default_slots = MemoryGuard::default_prefix_slots(budget);
    let fits = |context, slots: usize| {
        cfg.kv_cache_bytes(context)
            .and_then(|bytes| bytes.checked_mul(slots.max(1)))
            .is_some_and(|bytes| bytes as u64 <= usable)
    };
    let slots = requested_slots.unwrap_or_else(|| {
        let context = max_seq_len.unwrap_or(2048);
        (1..=default_slots).rev().find(|&slots| fits(context, slots)).unwrap_or(1)
    });
    let context = match max_seq_len {
        Some(n) if n > 0 && n <= i32::MAX as usize && fits(n, slots) => n,
        Some(n) => return Err(format!(
            "Qwen context {n} with {slots} prefix slots does not fit the KV budget ({:.2} GiB usable)",
            usable as f64 / GIB as f64,
        )),
        None => {
            let max = cfg.max_position_embeddings.max(2048);
            [32768, 16384, 8192, 4096, 2048].into_iter()
                .find(|&n| n <= max && fits(n, slots))
                .ok_or_else(|| format!(
                    "Qwen prefix slots {slots} cannot fit a 2048-token context ({:.2} GiB usable)",
                    usable as f64 / GIB as f64,
                ))?
        }
    };
    Ok((context, slots))
}

enum LoadMode {
    Inference,
    Serve { slots: Option<usize> },
}

pub fn load(dir: &Path, opts: QwenOpts) -> Result<LoadedQwen, String> {
    load_inner(dir, opts, LoadMode::Inference).map(|(qwen, _, _)| qwen)
}

pub fn load_for_serve(
    dir: &Path,
    opts: QwenOpts,
    slots: Option<usize>,
    ssd: Option<SsdCacheConfig>,
) -> Result<(LoadedQwen, QwenPrefixCache, usize), String> {
    let env = SsdCacheConfig::from_env();
    let config = ssd.or_else(|| env.clone());
    let (exact, fp8) = (opts.exact_prefill, opts.fp8_lm_head);
    let (mut q, guard, total) = load_inner(dir, opts, LoadMode::Serve { slots })?;
    startup::step(Step::Cache);
    q.v2 = Checkpoints::open(config, || identity(dir, exact, fp8), q.engine.max_seq_len)?;
    let prefix = if env.is_some() && total > 0 {
        let bytes = q
            .engine
            .snapshot_bytes()
            .checked_mul(total - 1)
            .ok_or("Qwen prefix cache size overflow")?;
        if bytes > 0 {
            guard.check_headroom(bytes as u64).map_err(|e| e.to_string())?;
        }
        let slots = (1..total)
            .map(|_| q.engine.alloc_snapshot(&guard))
            .collect::<Result<_, _>>()?;
        q.ram = Some(RamSlots {
            policy: PrefixLru::new(total),
            slots,
            prompt: Vec::new(),
        });
        QwenPrefixCache::new(0, &q.engine, &guard)?
    } else {
        QwenPrefixCache::new(total, &q.engine, &guard)?
    };
    Ok((q, prefix, total))
}

fn load_inner(
    dir: &Path,
    opts: QwenOpts,
    mode: LoadMode,
) -> Result<(LoadedQwen, MemoryGuard, usize), String> {
    let t0 = Instant::now();
    let cfg = Qwen3MoeConfig::from_file(dir.join("config.json"))?;
    let tokenizer = BareTokenizer::from_dir(dir)?;
    let guard = MemoryGuard::new(opts.mem_cfg);
    let weights = weights_bytes(dir)?;
    let (max_seq_len, total_slots) = match mode {
        LoadMode::Inference => (plan_max_seq_len(&cfg, &guard, weights, opts.max_seq_len)?, 1),
        LoadMode::Serve { slots } => {
            let budget = guard.compute_budget(weights).map_err(|e| e.to_string())?;
            plan_prefix_cache(&cfg, &budget, opts.max_seq_len, slots)?
        }
    };
    let dev = CudaDevice::get(0).map_err(|e| e.to_string())?;
    let ctx = CudaContext::primary(&dev).map_err(|e| e.to_string())?;
    startup::report(LoadEvent::Context(max_seq_len));
    startup::step(Step::Weights);
    let mut engine = Qwen3MoeEngine::load(dir, ctx, &guard, max_seq_len)?;
    if let Some(n) = opts.prefill_chunk {
        engine.set_prefill_chunk(n);
    }
    engine.set_exact_prefill(opts.exact_prefill);
    if opts.fp8_lm_head {
        engine.enable_fp8_lm_head(&guard)?;
    }
    let q = LoadedQwen {
        ram: None,
        v2: None,
        engine,
        tokenizer,
        load_ms: t0.elapsed().as_secs_f64() * 1000.0,
    };
    Ok((q, guard, total_slots))
}

fn fnv1a(ids: &[u32]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for id in ids {
        for b in id.to_le_bytes() {
            h ^= b as u64;
            h = h.wrapping_mul(0x0100_0000_01b3);
        }
    }
    h
}

pub fn run_inference(
    dir: &Path,
    opts: QwenOpts,
    prompt: &str,
    raw: bool,
    max_tokens: usize,
    sampling: &SamplingParams,
    reasoning_effort: f32,
) -> Result<(), String> {
    let mut q = load(dir, opts)?;
    let text = if raw {
        prompt.to_string()
    } else {
        render_qwen_chat(&[serde_json::json!({"role": "user", "content": prompt})], reasoning_effort)
    };
    let ids = q.tokenizer.encode(&text, false)?;
    q.engine.reset_caches()?;
    let gen = generate_stream(&mut q.engine, &ids, max_tokens, sampling, &mut |_| true)?;
    println!("=== BARE Inference (qwen3_moe) ===");
    println!("Cold Load  : {:.1} ms", q.load_ms);
    println!("Prompt Toks: {}", ids.len());
    println!("Prefill    : {:.1} ms", gen.prefill_ms);
    println!(
        "Decode     : {} tokens in {:.1} ms ({:.2} tok/s)",
        gen.token_ids.len(),
        gen.decode_ms,
        gen.decode_tok_s
    );
    println!("Token IDs  : {:?}", gen.token_ids);
    println!("Output     : {}", q.tokenizer.decode(&gen.token_ids, false)?);
    Ok(())
}

pub fn run_bench(
    dir: &Path,
    opts: QwenOpts,
    prompt: &str,
    tokens: usize,
    presentation: crate::bench_cli::Presentation,
) -> Result<String, String> {
    let fp8_dense = opts.fp8_lm_head;
    let mut q = load(dir, opts)?;
    let ids = q.tokenizer.encode(prompt, false)?;
    // Warm-up captures the decode graph outside the timed run.
    q.engine.reset_caches()?;
    let _ = generate_stream(&mut q.engine, &ids[..ids.len().min(16)], 2, &SamplingParams::default(), &mut |_| true)?;
    q.engine.reset_caches()?;
    let gen = generate_stream(
        &mut q.engine,
        &ids,
        tokens,
        &SamplingParams::default(),
        &mut |_| true,
    )?;
    let prefill_tok_s = ids.len() as f64 / (gen.prefill_ms / 1000.0).max(f64::EPSILON);
    let output_hash = format!("{:016x}", fnv1a(&gen.token_ids));
    let json = serde_json::json!({
        "model": dir.to_string_lossy(),
        "spec": false,
        "fp8_dense": fp8_dense,
        "prompt_tokens": ids.len(),
        "completion_tokens": gen.token_ids.len(),
        "cold_load_ms": q.load_ms,
        "ttft_ms": gen.prefill_ms,
        "prefill_tok_s": prefill_tok_s,
        "decode_tok_s": gen.decode_tok_s,
        "decode_tok_s_best": gen.decode_tok_s,
        "mean_k": 0.0,
        "accept_rate_pct": 0.0,
        "output_hash": output_hash,
        "warmup": 1,
        "iters": 1,
    });
    let tags: &[&str] = if fp8_dense { &["fp8-dense"] } else { &[] };
    Ok(crate::bench_cli::render_local(
        crate::bench_cli::LocalReport {
            model_id: crate::bench_cli::path_label(dir),
            mode_summary: crate::bench_cli::join_mode("local", tags, 1, 1),
            iterations: vec![crate::bench_cli::IterStat {
                solospec: None,
                prompt_tokens: ids.len(),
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
            }],
            cold_load_ms: q.load_ms,
            output_hash: Some(output_hash),
            provenance: crate::bench_cli::local_provenance(dir, false),
            json,
            presentation,
        },
    ))
}

/// Incremental detokenizer: emits only text that is complete UTF-8 (no trailing U+FFFD).
struct Detok {
    ids: Vec<u32>,
    prefix: usize,
    read: usize,
}

impl Detok {
    fn new() -> Self {
        Self { ids: Vec::new(), prefix: 0, read: 0 }
    }

    fn push(&mut self, tok: u32, t: &BareTokenizer) -> String {
        self.ids.push(tok);
        let prev = t.decode(&self.ids[self.prefix..self.read], false).unwrap_or_default();
        let now = t.decode(&self.ids[self.prefix..], false).unwrap_or_default();
        if now.ends_with('\u{FFFD}') || now.len() <= prev.len() {
            return String::new();
        }
        let delta = now[prev.len()..].to_string();
        self.prefix = self.read;
        self.read = self.ids.len();
        delta
    }
}

// QwenPrefixCache::new implicitly enables v1 for a nonempty environment
// directory. In that case use its public LRU and the same Qwen snapshots
// directly. The zero-slot cache still handles prompt checkpoints for n>1.
struct RamSlots {
    policy: PrefixLru,
    slots: Vec<QwenSnapshot>,
    prompt: Vec<u32>,
}
struct RamStore<'a> {
    slots: &'a mut [QwenSnapshot],
    engine: &'a mut Qwen3MoeEngine,
    cache: &'a QwenPrefixCache,
    prompt: &'a [u32],
    request: &'a [u32],
}
impl PrefixStore for RamStore<'_> {
    fn live_reuse(&self, p: &[u32], _: bool) -> usize {
        self.engine.prefix_reuse_len(p)
    }
    fn live_nonempty(&self) -> bool {
        self.engine.pos > 0
    }
    fn slot_reuse(&self, i: usize, p: &[u32], _: bool) -> usize {
        self.slots[i].prefix_reuse_len(p)
    }
    fn swap(&mut self, i: usize) -> Result<(), String> {
        self.engine.swap_state(&mut self.slots[i])
    }
    fn reset_live(&mut self) -> Result<(), String> {
        self.engine.reset_caches()
    }
    fn checkpoint_reuse(&self, p: &[u32], _: bool) -> usize {
        if p.len() > self.prompt.len() && p.starts_with(self.prompt) {
            self.prompt.len()
        } else {
            0
        }
    }
    fn restore_checkpoint(&mut self) -> Result<(), String> {
        self.cache
            .restore_prompt(self.engine, self.request)?
            .ok_or("lost RAM prompt")?;
        Ok(())
    }
}

fn identity(dir: &Path, exact: bool, fp8: bool) -> Result<Qwen3MoeCompatIdentity, String> {
    use std::os::unix::fs::MetadataExt;
    let mut model_fingerprint = bare_model::checkpoint_fingerprint(dir)?;
    // The shared helper already includes every indexed shard's file stamp.
    if !dir.join("model.safetensors.index.json").exists() {
        let m = dir
            .join("model.safetensors")
            .metadata()
            .map_err(|e| e.to_string())?;
        let stamp = m.ino() ^ m.len().rotate_left(17) ^ m.mtime_nsec() as u64;
        for (byte, salt) in model_fingerprint
            .iter_mut()
            .zip(stamp.to_le_bytes().into_iter().chain(m.mtime().to_le_bytes()))
        {
            *byte ^= salt;
        }
    }
    let mut flags = if exact { 0 } else { quant_flags::MMA_PREFILL };
    if fp8 {
        flags |= quant_flags::FP8_DENSE;
    }
    Ok(Qwen3MoeCompatIdentity {
        model_fingerprint,
        sm_arch_code: 1210,
        exec_mode: if exact {
            ExecModeWire::Exact
        } else {
            ExecModeWire::Fast
        },
        quant_flags: flags,
        adapter_fp: [0; 16],
        drafter_fp: [0; 16],
    })
}

struct Checkpoints {
    store: Mutex<V2Store>,
    dir: PathBuf,
    id: Qwen3MoeCompatIdentity,
    meta: PageMetaTable,
    sampler: Option<SamplerWire>,
    resume_pos: Option<usize>,
    pending_spill: bool,
}
impl Checkpoints {
    fn open(
        config: Option<SsdCacheConfig>,
        identity: impl FnOnce() -> Result<Qwen3MoeCompatIdentity, String>,
        capacity: usize,
    ) -> Result<Option<Self>, String> {
        let Some(cfg) = config else {
            eprintln!("[qwen3] no SSD directory configured, checkpoints disabled");
            return Ok(None);
        };
        let store = match V2Store::open_with_config(V2StoreConfig {
            dir: cfg.dir.clone(),
            max_bytes: cfg.max_bytes,
            ..Default::default()
        }) {
            Ok(store) => store,
            Err(
                StoreError::Index(IndexError::StoreLocked)
                | StoreError::Lock(bare_model::prefix_cache::ssd_cache::lock::LockError::AlreadyLocked(_)),
            ) => {
                eprintln!(
                    "[qwen3] SSD directory {} locked, checkpoints disabled",
                    cfg.dir.display()
                );
                return Ok(None);
            }
            Err(e) => return Err(e.to_string()),
        };
        Ok(Some(Self {
            store: Mutex::new(store),
            dir: cfg.dir,
            id: identity()?,
            meta: PageMetaTable::new(capacity.div_ceil(PAGE_TOKENS)),
            sampler: None,
            resume_pos: None,
            pending_spill: false,
        }))
    }
    fn visit<T>(
        &mut self,
        engine: &mut Qwen3MoeEngine,
        op: impl FnOnce(&mut V2Store, &mut dyn HybridPageSource) -> StoreResult<T>,
    ) -> StoreResult<T> {
        let mut source = Qwen3MoeHybridAdapter::new(engine, &self.id)
            .map_err(StoreError::Source)?
            .with_page_meta(self.meta.clone())
            .map_err(StoreError::Source)?;
        source.set_sampler(self.sampler.clone());
        let store = self
            .store
            .get_mut()
            .map_err(|_| StoreError::Index(IndexError::NeedsRecovery))?;
        let result = store
            .poll_lru_spills(&mut source)
            .and_then(|_| op(store, &mut source));
        if result.is_err() && source.committed_tokens().is_empty() {
            self.sampler = None;
            self.resume_pos = None;
        }
        self.meta = source.into_page_meta();
        result
    }
    fn best(
        &mut self,
        engine: &mut Qwen3MoeEngine,
        prompt: &[u32],
        reuse: usize,
    ) -> StoreResult<Option<usize>> {
        let capacity = engine.max_seq_len;
        self.visit(engine, |store, source| {
            let tier = GuaranteeTier::KvRestore;
            let Some(hit) = store
                .best_prefix_match(prompt, &source.compat_spec(), tier, false)
                .filter(|h| h.matched_tokens > reuse && h.matched_tokens < capacity)
            else {
                return Ok(None);
            };
            let report = if let Some(id) = hit.ckpt_id {
                store.restore_by_selector(V2Selector::Id(id), source, tier, false)?
            } else {
                store.restore_lru(
                    hit.lru_id.ok_or(StoreError::Invalid("missing LRU id"))?,
                    source,
                    tier,
                    false,
                )?
            };
            Ok(Some(report.restored_tokens))
        })
    }
    fn adopt(
        &mut self,
        engine: &mut Qwen3MoeEngine,
        report: &V2RestoreReport,
    ) -> Result<(), CheckpointError> {
        if report.achieved_tier == GuaranteeTier::ContextOnly {
            validate_context(&report.committed_tokens, engine.max_seq_len, engine.config().vocab_size)?;
        }
        self.pending_spill = false;
        self.sampler = None;
        self.resume_pos = None;
        if report.achieved_tier == GuaranteeTier::ContextOnly {
            self.meta.reset_all();
            engine.reset_caches().map_err(CheckpointError::Io)?;
            if let Err(e) = engine.prefill(&report.committed_tokens) {
                let _ = engine.reset_caches();
                return Err(CheckpointError::Io(e));
            }
        } else if let Some(wire) = &report.sampler {
            sampler_from_wire(wire).map_err(CheckpointError::Integrity)?;
            self.sampler = Some(wire.clone());
            self.resume_pos = (report.achieved_tier == GuaranteeTier::BitwiseContinuation)
                .then_some(report.committed_tokens.len());
        }
        Ok(())
    }
}

// A context-only fallback may come from a different vocabulary. Check
// every token before replacing live KV or launching embedding lookup.
fn validate_context(tokens: &[u32], capacity: usize, vocab: usize) -> Result<(), CheckpointError> {
    if tokens.is_empty() || tokens.len() > capacity || tokens.iter().any(|&t| t as usize >= vocab) {
        return Err(CheckpointError::Incompatible("checkpoint does not fit Qwen3 context or vocabulary".into()));
    }
    Ok(())
}

fn initial_sampler(
    params: &SamplingParams,
    ids: &[u32],
    resume: Option<usize>,
    wire: Option<SamplerWire>,
) -> Result<RestoredSampler, String> {
    if let (Some(pos), Some(wire)) = (resume, wire) {
        let mut saved = sampler_from_wire(&wire)?;
        let p = &saved.params;
        if pos <= ids.len()
            && p.seed == params.seed
            && p.temperature == params.temperature
            && p.top_k == params.top_k
            && p.top_p == params.top_p
            && p.presence_penalty == params.presence_penalty
            && p.repetition_penalty == params.repetition_penalty
        {
            saved.history.extend(&ids[pos..]);
            return Ok(saved);
        }
    }
    Ok(RestoredSampler {
        params: params.clone(),
        rng: (!params.is_greedy()).then(|| Rng::from_seed(params.seed)),
        history: params.history(ids),
        prompt_len: ids.len() as u32,
    })
}

// Capture the actual RNG cursor, including unseeded sampling. A normal cache
// hit starts a new request. Only an explicit, matching restore can resume it.
fn generate_cached(
    engine: &mut Qwen3MoeEngine,
    cache: &mut Checkpoints,
    ids: &[u32],
    prefilled: usize,
    params: &SamplingParams,
    max: usize,
    on_tokens: &mut dyn FnMut(&[u32]) -> bool,
) -> Result<bare_model::GenOutput, String> {
    let started = Instant::now();
    let mut state = initial_sampler(params, ids, cache.resume_pos.take(), cache.sampler.take())?;
    let mut greedy = engine.prefill(&ids[prefilled..])?;
    let limit = max.min(engine.remaining_output_tokens());
    let mut token_ids = Vec::new();
    let mut decode = Instant::now();
    for step in 0..limit {
        // At capacity the last prediction cannot itself be committed. Keep
        // the sampler at the last boundary that has matching KV.
        let full = engine.pos == engine.max_seq_len;
        if full {
            cache.sampler = Some(sampler_to_wire(
                params,
                state.rng.as_ref(),
                &state.history,
                state.prompt_len,
            )?);
        }
        let next = if params.is_greedy() {
            greedy
        } else {
            params.sample(
                engine.logits(),
                engine.config().vocab_size,
                &state.history,
                state.rng.as_mut().ok_or("missing checkpoint RNG")?,
            )
        };
        if step == 0 {
            decode = Instant::now();
        }
        token_ids.push(next);
        state.history.push(next);
        let more = on_tokens(&[next]) && !engine.is_stop_token(next);
        if full {
            break;
        }
        greedy = engine.decode_step(next)?;
        if !more {
            break;
        }
    }
    if cache.sampler.is_none() {
        cache.sampler = Some(sampler_to_wire(
            params,
            state.rng.as_ref(),
            &state.history,
            state.prompt_len,
        )?);
    }
    cache.pending_spill = true;
    let decode_ms = decode.elapsed().as_secs_f64() * 1000.;
    let decode_tok_s = token_ids.len().saturating_sub(1) as f64 * 1000. / decode_ms.max(f64::EPSILON);
    Ok(bare_model::GenOutput {
        token_ids,
        prefill_ms: decode.duration_since(started).as_secs_f64() * 1000.,
        decode_ms,
        decode_tok_s,
    })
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
        | StoreError::Lock(bare_model::prefix_cache::ssd_cache::lock::LockError::AlreadyLocked(_)) => {
            E::Busy(message)
        }
        StoreError::Lock(bare_model::prefix_cache::ssd_cache::lock::LockError::Io(_)) => E::Io(message),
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

pub struct QwenBackend {
    // Drop snapshots before the engine releases its CUDA context.
    prefix: QwenPrefixCache,
    q: LoadedQwen,
    model_id: String,
    think_start: Option<u32>,
    think_end: Option<u32>,
    stop_ids: Vec<u32>,
}

impl Checkpoints {
    fn list_checkpoints(&self) -> Result<Vec<CheckpointSummaryDto>, CheckpointError> {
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

    fn verify_checkpoint(
        &self,
        sel: &CheckpointSelectorDto,
    ) -> Result<VerifyCheckpointResponse, CheckpointError> {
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

    fn unpin_checkpoint(&mut self, sel: &CheckpointSelectorDto) -> Result<(), CheckpointError> {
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

    fn locked_store(&self) -> Result<(std::sync::MutexGuard<'_, V2Store>, &Path), CheckpointError> {
        Ok((
            self.store
                .lock()
                .map_err(|_| CheckpointError::Busy("checkpoint store unavailable".into()))?,
            &self.dir,
        ))
    }
}

impl QwenBackend {
    pub fn new(q: LoadedQwen, prefix: QwenPrefixCache, model_id: String) -> Result<Self, String> {
        let single = |s: &str| -> Option<u32> {
            let ids = q.tokenizer.encode(s, false).ok()?;
            (ids.len() == 1).then(|| ids[0])
        };
        let mut stop_ids = vec![q.engine.config().eos_token_id];
        stop_ids.extend(single("<|endoftext|>"));
        Ok(Self { think_start: single("<think>"), think_end: single("</think>"), stop_ids, prefix, q, model_id })
    }
}

pub fn request_tokens(q: &LoadedQwen, params: &GenerateParams) -> Result<Vec<u32>, String> {
    if !params.image_urls.is_empty() {
        return Err(String::from("qwen3_moe is text-only"));
    }
    if params.is_chat {
        let text = if params.messages.is_empty() {
            render_qwen_chat(
                &[serde_json::json!({"role": "user", "content": params.prompt})],
                params.reasoning_effort,
            )
        } else {
            // The renderer only reads the history; do not deep-clone it for
            // every token-count or generation request.
            render_qwen_chat(&params.messages, params.reasoning_effort)
        };
        q.tokenizer.encode(&text, false)
    } else {
        q.tokenizer.encode(&params.prompt, false)
    }
}

impl InferenceBackend for QwenBackend {
    fn after_turn(&mut self) -> bool {
        let Some(cache) = self.q.v2.as_mut() else {
            return false;
        };
        if !std::mem::take(&mut cache.pending_spill) {
            return false;
        }
        cache
            .visit(&mut self.q.engine, |store, source| {
                store.enqueue_lru_spill(source)
            })
            .unwrap_or_else(|e| {
                eprintln!("[qwen3] SSD spill failed: {e}");
                false
            })
    }

    fn save_checkpoint(
        &mut self,
        req: &SaveCheckpointRequest,
    ) -> Result<SaveCheckpointResponse, CheckpointError> {
        let cache = self.q.v2.as_mut().ok_or(CheckpointError::Unsupported)?;
        if let Some(tag) = &req.tag {
            validate_checkpoint_tag(tag)?;
        }
        if self.q.engine.committed_tokens().is_empty() {
            return Err(CheckpointError::NotFound("no committed conversation".into()));
        }
        let report = cache
            .visit(&mut self.q.engine, |store, source| {
                store.save_pinned(source, None, req.tag.as_deref(), model_tier(req.tier))
            })
            .map_err(checkpoint_error)?;
        let (store, dir) = cache.locked_store()?;
        Ok(SaveCheckpointResponse {
            checkpoint: checkpoint_summary(&store, dir, report.ckpt_id, req.tag.clone())?,
            written_bytes: report.bytes_written,
        })
    }
    fn restore_checkpoint(
        &mut self,
        req: &RestoreCheckpointRequest,
    ) -> Result<RestoreCheckpointResponse, CheckpointError> {
        let cache = self.q.v2.as_mut().ok_or(CheckpointError::Unsupported)?;
        let sel = selector(&req.selector)?;
        let report = cache
            .visit(&mut self.q.engine, |store, source| {
                store.restore_by_selector(sel, source, model_tier(req.min_tier), req.allow_context_fallback)
            })
            .map_err(checkpoint_error)?;
        cache.adopt(&mut self.q.engine, &report)?;
        Ok(RestoreCheckpointResponse {
            id: report.ckpt_id.0,
            tier: wire_tier(report.achieved_tier),
            restored_tokens: report.restored_tokens as u32,
            reprefill_tokens: (report.committed_tokens.len() - report.restored_tokens) as u32,
        })
    }
    fn list_checkpoints(&self) -> Result<Vec<CheckpointSummaryDto>, CheckpointError> {
        self.q
            .v2
            .as_ref()
            .ok_or(CheckpointError::Unsupported)?
            .list_checkpoints()
    }
    fn verify_checkpoint(
        &self,
        sel: &CheckpointSelectorDto,
    ) -> Result<VerifyCheckpointResponse, CheckpointError> {
        self.q
            .v2
            .as_ref()
            .ok_or(CheckpointError::Unsupported)?
            .verify_checkpoint(sel)
    }
    fn unpin_checkpoint(&mut self, sel: &CheckpointSelectorDto) -> Result<(), CheckpointError> {
        self.q
            .v2
            .as_mut()
            .ok_or(CheckpointError::Unsupported)?
            .unpin_checkpoint(sel)
    }

    fn set_prefill_counter(&mut self, counter: Arc<AtomicU64>) {
        self.q.engine.set_prefill_counter(counter);
    }

    fn model_id(&self) -> &str {
        &self.model_id
    }

    fn count_tokens(&mut self, params: &GenerateParams) -> Result<usize, String> {
        request_tokens(&self.q, params).map(|tokens| tokens.len())
    }

    fn generate_stream(
        &mut self,
        params: &GenerateParams,
        on_event: &mut dyn FnMut(StreamEvent) -> bool,
    ) -> Result<GenerateStats, String> {
        let t_request = Instant::now();
        let ids = request_tokens(&self.q, params)?;
        let prompt_tokens = ids.len();
        let (pick, prefilled) = prepare_prefix(&mut self.prefix, &mut self.q, &ids, params)?;
        let reuse = pick.reuse;
        if !on_event(StreamEvent::Start { prompt_tokens, cached_tokens: reuse }) {
            if let Some(cache) = &mut self.q.v2 {
                cache.resume_pos = None;
                cache.sampler = None;
            }
            return Ok(GenerateStats { prompt_tokens, cached_tokens: reuse, ssd_spilled: pick.ssd_spilled, ssd_restored: pick.ssd_restored, ..Default::default() });
        }
        let sampling = crate::sampling_params(params);
        // Chat prompts that disable thinking already contain the closed think block.
        let mut in_think = params.is_chat && params.reasoning_effort > 0.0;
        let mut detok = Detok::new();
        let mut ttft_ms = None;
        let mut content_tail = String::new();
        let mut content_started = false;
        let mut stopped = false;
        let (think_start, think_end) = (self.think_start, self.think_end);
        let stop_ids = self.stop_ids.clone();
        let tokenizer = &self.q.tokenizer;
        let stops = &params.stop;
        let mut on_tokens = |new: &[u32]| -> bool {
            on_event(StreamEvent::OutputTokens(new.len()));
            if ttft_ms.is_none() {
                ttft_ms = Some(t_request.elapsed().as_secs_f64() * 1000.0);
            }
            for &tok in new {
                if stop_ids.contains(&tok) {
                    stopped = true;
                    return false;
                }
                if Some(tok) == think_start {
                    in_think = true;
                    continue;
                }
                if Some(tok) == think_end {
                    in_think = false;
                    continue;
                }
                let mut delta = detok.push(tok, tokenizer);
                if delta.is_empty() {
                    continue;
                }
                if in_think {
                    if !on_event(StreamEvent::Reasoning(delta)) {
                        return false;
                    }
                    continue;
                }
                if !content_started {
                    // Drop the newlines that follow </think>.
                    delta = delta.trim_start_matches('\n').to_string();
                    if delta.is_empty() {
                        continue;
                    }
                    content_started = true;
                }
                if !stops.is_empty() {
                    content_tail.push_str(&delta);
                    if let Some(cut) = find_stop_suffix(&content_tail, stops) {
                        let keep = content_tail.len() - cut;
                        let emit = if delta.len() > keep { delta[..delta.len() - keep].to_string() } else { String::new() };
                        stopped = true;
                        if !emit.is_empty() {
                            on_event(StreamEvent::Content(emit));
                        }
                        return false;
                    }
                }
                if !on_event(StreamEvent::Content(delta)) {
                    return false;
                }
            }
            true
        };
        let gen = if let Some(cache) = &mut self.q.v2 {
            generate_cached(
                &mut self.q.engine, cache, &ids, prefilled, &sampling, params.max_tokens, &mut on_tokens,
            )?
        } else {
            bare_model::generate_stream_after(
                &mut self.q.engine,
                &ids[..prefilled],
                &ids[prefilled..],
                params.max_tokens,
                &sampling,
                &mut on_tokens,
            )?
        };
        let completion_tokens = gen.token_ids.len();
        let finish_reason = if completion_tokens >= params.max_tokens && !stopped { "length" } else { "stop" };
        Ok(GenerateStats {
            prompt_tokens,
            cached_tokens: reuse,
            ssd_spilled: pick.ssd_spilled,
            ssd_restored: pick.ssd_restored,
            completion_tokens,
            finish_reason: finish_reason.to_string(),
            stop_sequence: None,
            ttft_ms,
            decode_tok_s: Some(gen.decode_tok_s),
            accept_rate_pct: None,
            mean_k: None,
            accepted_per_round: None,
            prefix_cache_hit: Some(reuse > 0),
            reasoning_tokens: None,
            solospec: None,
        })
    }
}

pub fn prepare_prefix(
    cache: &mut QwenPrefixCache,
    q: &mut LoadedQwen,
    prompt: &[u32],
    params: &GenerateParams,
) -> Result<(PrefixPick, usize), String> {
    let engine = &mut q.engine;
    let live = engine.prefix_reuse_len(prompt);
    if let Some(v) = &mut q.v2 {
        v.pending_spill = false;
        if live == 0 || params.choice_index > 0 {
            v.meta.reset_all();
            v.resume_pos = None;
            v.sampler = None;
        }
    }
    if params.choice_index > 0 {
        let reuse = cache.restore_prompt(engine, prompt)?.unwrap_or(0);
        if reuse == 0 {
            engine.reset_caches()?;
        }
        return Ok((
            PrefixPick {
                reuse,
                restored_slot: None,
                evicted_slot: None,
                ssd_spilled: false,
                ssd_restored: false,
            },
            reuse,
        ));
    }
    let mut pick = if let Some(ram) = &mut q.ram {
        ram.policy.prepare(
            &mut RamStore {
                engine,
                cache,
                slots: &mut ram.slots,
                prompt: &ram.prompt,
                request: prompt,
            },
            prompt,
            false,
        )?
    } else {
        cache.prepare(engine, prompt)?
    };
    if let Some(v) = &mut q.v2 {
        if pick.reuse != live || pick.restored_slot.is_some() {
            v.meta.reset_all();
            v.resume_pos = None;
            v.sampler = None;
        }
        match v.best(engine, prompt, pick.reuse) {
            Ok(Some(n)) => {
                pick.reuse = n;
                pick.ssd_restored = true;
                pick.restored_slot = None;
                v.resume_pos = None;
                v.sampler = None;
            }
            Ok(None) => {}
            Err(e) => {
                eprintln!("[qwen3] SSD restore failed: {e}");
                engine.reset_caches()?;
                v.meta.reset_all();
                v.sampler = None;
                v.resume_pos = None;
                pick.reuse = 0;
            }
        }
        invalidate_from_pos(&mut v.meta, pick.reuse);
        if v.resume_pos.is_none() {
            v.sampler = None;
        }
    }
    if pick.restored_slot.is_some() || pick.reuse > 0 {
        crate::log_prefix_cache(pick, prompt.len());
    }
    let mut prefilled = pick.reuse;
    if (params.choice_count > 1 || (params.retain_prompt && (cache.retains_prefixes() || q.ram.is_some())))
        && prompt.len() > 1
    {
        let checkpoint = prompt.len() - 1;
        if checkpoint > prefilled {
            engine.prefill(&prompt[prefilled..checkpoint])?;
            prefilled = checkpoint;
        }
        if let Some(ram) = &mut q.ram {
            ram.prompt.clear();
        }
        if let Err(e) = cache.save_prompt(engine) {
            if params.choice_count > 1 {
                return Err(e);
            }
            eprintln!("[prefix-cache] could not save Qwen prompt for retry: {e}");
        } else if let Some(ram) = &mut q.ram {
            ram.prompt.extend_from_slice(engine.committed_tokens());
        }
    }
    Ok((pick, prefilled))
}

pub fn run_serve(
    dir: &Path,
    opts: QwenOpts,
    bind_addr: &str,
    model_id: String,
    config: ServeConfig,
    prefix_slots: Option<usize>,
    ssd: Option<SsdCacheConfig>,
) -> Result<(), String> {
    let (q, prefix, total) = load_for_serve(dir, opts, prefix_slots, ssd)?;
    if config.on_listening.is_none() {
        println!(
            "bare serve listening on http://{bind_addr} (qwen3_moe, loaded in {:.1} ms, max_seq_len={}, prefix_slots={total}, auth={})",
            q.load_ms,
            q.engine.max_seq_len,
            config.api_key.is_some()
        );
    }
    serve_http_with_config(bind_addr, QwenBackend::new(q, prefix, model_id)?, config)
}


#[cfg(test)]
mod tests {
    use super::*;
    use bare_runtime::mem_guard::{HostMemInfo, MemoryProfile};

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
            S::Lock(LockError::Io(io())),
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

    #[test]
    fn context_fallback_and_bitwise_sampler_boundaries() {
        assert!(validate_context(&[1, 2], 2, 3).is_ok());
        assert!(validate_context(&[1, 2], 1, 3).is_err());
        assert!(validate_context(&[1, 3], 2, 3).is_err());
        let params = SamplingParams {
            seed: Some(7),
            temperature: 0.8,
            presence_penalty: 0.5,
            ..Default::default()
        };
        let mut rng = Rng::from_seed(params.seed);
        let first = rng.next_u64();
        let mut history = params.history(&[1]);
        history.push(2);
        let wire = sampler_to_wire(&params, Some(&rng), &history, 1).unwrap();
        let resumed = initial_sampler(&params, &[1, 2, 3], Some(2), Some(wire.clone())).unwrap();
        assert_eq!(resumed.rng.unwrap().next_u64(), rng.next_u64());
        history.push(3);
        assert_eq!(resumed.history.snapshot_tokens(), history.snapshot_tokens());
        let fresh = initial_sampler(&params, &[1, 2, 3], None, Some(wire)).unwrap();
        assert_eq!(fresh.rng.unwrap().next_u64(), first);
    }

    #[test]
    fn identity_store_lifecycle_and_lock_fallback() {
        use bare_model::prefix_cache::ssd_cache::{
            format::{encode_checkpoint_file, CheckpointManifest},
            index::{Checkpoint, PinIndex},
        };
        let dir = std::env::temp_dir().join(format!(
            "bare-qwen3-v2-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir(&dir).unwrap();
        let weights = dir.join("model.safetensors");
        std::fs::write(&weights, b"weight").unwrap();
        let before = identity(&dir, true, false).unwrap();
        std::fs::write(&weights, b"changed weights").unwrap();
        let id = identity(&dir, true, false).unwrap();
        assert_ne!(before.model_fingerprint, id.model_fingerprint);
        assert_eq!(id.exec_mode, ExecModeWire::Exact);
        let fast = identity(&dir, false, true).unwrap();
        assert_eq!(fast.exec_mode, ExecModeWire::Fast);
        assert_eq!(
            fast.quant_flags,
            quant_flags::MMA_PREFILL | quant_flags::FP8_DENSE
        );
        let root = dir.join("cache");
        let cfg = Some(SsdCacheConfig::new(&root, 1 << 24));
        assert!(Checkpoints::open(None, || unreachable!(), 128).unwrap().is_none());
        let mut index = PinIndex::open_and_recover(&root, |_, _, _| unreachable!()).unwrap();
        std::fs::write(root.join("legacy.bssd"), b"legacy").unwrap();
        assert!(Checkpoints::open(cfg.clone(), || Ok(id.clone()), 128)
            .unwrap()
            .is_none());
        let ckpt_id = index.allocate_ckpt_id().unwrap();
        let layout = bare_model::qwen3_moe_v2::Qwen3MoeV2Layout {
            num_hidden_layers: 2,
            head_dim: 8,
            num_kv_heads: 1,
            vocab_size: 32,
        };
        let m = CheckpointManifest {
            recorded_tier: GuaranteeTier::ContextOnly,
            ckpt_id: CkptId(ckpt_id),
            parent_ckpt_id: None,
            created_unix_ms: 123,
            tail_kv_tokens: 0,
            mutable_state_bytes: 0,
            mutable_state_crc32c: 0,
            compat: layout.compat_spec(&id).unwrap(),
            page_refs: vec![],
            committed_tokens: vec![1, 2, 3],
            sampler: None,
        };
        let bytes = encode_checkpoint_file(&m, &[]).unwrap();
        let checkpoint = Checkpoint {
            ckpt_id,
            parent_ckpt_id: 0,
            created_unix_ms: 123,
            manifest_sha256: bytes[92..124].try_into().unwrap(),
        };
        index
            .publish_pinned_checkpoint(checkpoint, Some("demo"), &bytes, &[], &[])
            .unwrap();
        drop(index);
        let mut cache = Checkpoints::open(cfg.clone(), || Ok(id.clone()), 128)
            .unwrap()
            .unwrap();
        let entries = cache.list_checkpoints().unwrap();
        assert_eq!(entries.len(), 1);
        assert_eq!(entries[0].tag.as_deref(), Some("demo"));
        assert_eq!(entries[0].committed_tokens, 3);
        assert_eq!(entries[0].tier, CheckpointTierDto::ContextOnly);
        assert_eq!(entries[0].stored_bytes, bytes.len() as u64);
        let tag = CheckpointSelectorDto::Tag("demo".into());
        assert!(cache.verify_checkpoint(&tag).unwrap().valid);
        cache.unpin_checkpoint(&tag).unwrap();
        assert!(matches!(
            cache.verify_checkpoint(&tag),
            Err(CheckpointError::NotFound(_))
        ));
        drop(cache);
        let reopened = Checkpoints::open(cfg, || Ok(id), 128).unwrap().unwrap();
        assert!(reopened.list_checkpoints().unwrap().is_empty());
        drop(reopened);
        assert_eq!(std::fs::read(root.join("legacy.bssd")).unwrap(), b"legacy");
        std::fs::remove_dir_all(dir).unwrap();
    }

    fn plan_fixture() -> (Qwen3MoeConfig, MemoryBudget) {
        let cfg = Qwen3MoeConfig::from_json(r#"{
            "model_type": "qwen3_moe", "bos_token_id": 151643, "eos_token_id": 151645,
            "hidden_size": 2048, "moe_intermediate_size": 768, "head_dim": 128,
            "num_attention_heads": 32, "num_key_value_heads": 4, "num_experts": 128,
            "num_experts_per_tok": 8, "num_hidden_layers": 48, "rms_norm_eps": 1e-6,
            "rope_theta": 1000000.0, "vocab_size": 151936, "max_position_embeddings": 40960
        }"#).unwrap();
        let guard = MemoryGuard::new(MemoryGuardConfig::default());
        let info = HostMemInfo::parse(
            "MemTotal: 134217728 kB\nMemAvailable: 37224448 kB\nSwapTotal: 0 kB\nSwapFree: 0 kB\n",
        ).unwrap();
        let mut budget = guard.compute_budget_from_info(&info, 18 * GIB).unwrap();
        budget.kv_arena_bytes = 5 * GIB + 512 * MIB; // 3 GiB after scratch and safety.
        (cfg, budget)
    }

    #[test]
    fn qwen_serve_budget_counts_live_and_stored_slots() {
        let (cfg, mut budget) = plan_fixture();
        assert!(matches!(budget.profile, MemoryProfile::Spark128GB));
        assert_eq!(plan_prefix_cache(&cfg, &budget, None, None).unwrap(), (16384, 2));
        assert_eq!(plan_prefix_cache(&cfg, &budget, None, Some(4)).unwrap(), (8192, 4));
        assert_eq!(plan_prefix_cache(&cfg, &budget, None, Some(1)).unwrap(), (32768, 1));
        assert_eq!(plan_prefix_cache(&cfg, &budget, None, Some(0)).unwrap(), (32768, 0));

        budget.profile = MemoryProfile::Spark64GB;
        assert_eq!(plan_prefix_cache(&cfg, &budget, None, None).unwrap(), (32768, 1));
    }

    #[test]
    fn qwen_serve_auto_slots_respect_explicit_context_and_budget() {
        let (cfg, mut budget) = plan_fixture();
        assert_eq!(plan_prefix_cache(&cfg, &budget, Some(32768), None).unwrap(), (32768, 1));
        assert!(plan_prefix_cache(&cfg, &budget, Some(32768), Some(2)).is_err());
        assert!(plan_prefix_cache(&cfg, &budget, None, Some(usize::MAX)).is_err());
        assert!(plan_prefix_cache(&cfg, &budget, Some(0), None).is_err());

        budget.kv_arena_bytes = 2 * GIB + 768 * MIB;
        assert_eq!(plan_prefix_cache(&cfg, &budget, None, None).unwrap(), (2048, 1));
        assert!(plan_prefix_cache(&cfg, &budget, None, Some(2)).is_err());
    }
}
