//! NemoChonk for the model-agnostic drivers: the target engine, its MTP drafter, the tokenizer,
//! prefix snapshots, and `.bssd` v2 checkpoints behind one [`BareModelEngine`].
//!
//! With the drafter loaded, [`BareModelEngine::greedy_step`] runs a round of drafts and one
//! verify pass, then answers the following steps from it for as long as they feed back the
//! predicted tokens. The verify pass is committed only as far as it was consumed, so the engine
//! can stop or change course after any token. The output is that of plain decoding, bit for bit.

use std::path::Path;
use std::sync::OnceLock;
use std::time::Instant;

use bare_cuda::vmm::{vmm_disabled_by_env, VmmSlabStats};
use bare_cuda::DeviceBuffer;

use crate::engine::GenOutput;
use crate::model_engine::{generate_stream_after, BareModelEngine};
use crate::nemochonk_cache::{checkpoint_fingerprint, NemoChonkPrefixCache, NemoChonkSnapshot};
use crate::nemochonk_config::NemoChonkConfig;
use crate::nemochonk_cuda::{NemoChonkCudaEngine, NemoChonkCudaOptions, PREFILL_ROWS};
use crate::nemochonk_kv::{NemoChonkGdpSnapshot, NemoChonkKvLayout, NEMOCHONK_PAGE_TOKENS};
use crate::nemochonk_mtp::{
    accepted_drafts, verify_row, DraftHeadRef, NemoChonkMtpDrafter, Q4DraftHead, MAX_DRAFT_DEPTH,
};
use crate::nemochonk_v2::{NemoChonkCompatIdentity, NemoChonkHybridAdapter, NemoChonkStateDevice};
use crate::prefix_cache::ssd_cache::format::{CkptId, ExecModeWire, GuaranteeTier, SamplerWire};
use crate::prefix_cache::ssd_cache::page_state::PageMetaTable;
use crate::prefix_cache::ssd_cache::sampler_bridge::runtime_build_sha256;
use crate::prefix_cache::ssd_cache::v2_store::{
    V2RestoreReport, V2SaveReport, V2Selector, V2Store,
};
use crate::sampling::{Rng, SamplingParams, SamplingScratch};
use crate::tekken::TekkenTokenizer;

/// `</s>`.
const EOS_TOKEN_ID: u32 = 2;
/// The kernels are built for sm_121a.
const SM_ARCH_CODE: u32 = 1210;

pub struct NemoChonkEngineOptions {
    /// `verify_rows` and `extra_resident_bytes` are set for the drafter.
    pub cuda: NemoChonkCudaOptions,
    /// Load the MTP drafter if the checkpoint has one.
    pub load_mtp: bool,
    /// Tokens per draft, up to [`MAX_DRAFT_DEPTH`]; by default what the checkpoint was trained
    /// for.
    pub draft_depth: Option<usize>,
    /// Host memory for prefix snapshots; 0 keeps none.
    pub prefix_cache_bytes: usize,
    /// Checkpoint store behind the prefix snapshots.
    pub prefix_store: Option<V2Store>,
}

impl Default for NemoChonkEngineOptions {
    fn default() -> Self {
        Self {
            cuda: NemoChonkCudaOptions::default(),
            load_mtp: true,
            draft_depth: None,
            prefix_cache_bytes: 0,
            prefix_store: None,
        }
    }
}

/// Drafting totals since the engine was loaded.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct NemoChonkMtpStats {
    pub drafted_tokens: u64,
    pub accepted_tokens: u64,
    pub rounds: u64,
}

impl NemoChonkMtpStats {
    /// Accepted drafts per round. Each round yields one more token, the target's own.
    pub fn mean_accepted_per_round(&self) -> f64 {
        if self.rounds == 0 {
            0.0
        } else {
            self.accepted_tokens as f64 / self.rounds as f64
        }
    }

    fn record(&mut self, drafted: usize, accepted: usize) {
        self.drafted_tokens += drafted as u64;
        self.accepted_tokens += accepted as u64;
        self.rounds += 1;
    }
}

/// A verified greedy draft that the caller consumes one token at a time.
#[derive(Debug)]
struct Round {
    /// The anchor and the drafts the target agrees with.
    tokens: Vec<u32>,
    /// The target's choice after each of `tokens`.
    next: Vec<u32>,
    /// How many of `tokens` were consumed.
    used: usize,
}

impl Round {
    /// The first token of `tokens` is consumed by the step that starts the round.
    fn new(anchor: u32, drafts: &[u32], mut greedy: Vec<u32>) -> Self {
        let accepted = accepted_drafts(drafts, &greedy);
        greedy.truncate(accepted + 1);
        let mut tokens = vec![anchor];
        tokens.extend(&drafts[..accepted]);
        Self {
            tokens,
            next: greedy,
            used: 1,
        }
    }

    /// Consumes `token` if it is the next one of the round.
    fn advance(&mut self, token: u32) -> Option<u32> {
        if self.tokens.get(self.used) != Some(&token) {
            return None;
        }
        self.used += 1;
        Some(self.next[self.used - 1])
    }
}

/// Single-sequence NemoChonk engine with speculative decoding and checkpoints.
pub struct NemoChonkEngine {
    target: NemoChonkCudaEngine,
    drafter: Option<NemoChonkMtpDrafter>,
    tokenizer: TekkenTokenizer,
    depth: usize,
    /// At most one of `shortlist` and `q4_head` is set.
    shortlist: Option<DeviceBuffer>,
    q4_head: Option<Q4DraftHead>,
    layout: NemoChonkKvLayout,
    fingerprint: [u8; 32],
    cache: Option<NemoChonkPrefixCache>,
    /// Which pages of the sequence a checkpoint store already holds.
    pages: PageMetaTable,
    /// Consumed input tokens.
    prefix: Vec<u32>,
    round: Option<Round>,
    /// Logits after the round's last consumed token, once someone asked for them.
    round_logits: OnceLock<Vec<f32>>,
    stats: NemoChonkMtpStats,
    /// A step failed, so target, drafter and prefix may disagree.
    broken: bool,
}

impl NemoChonkEngine {
    pub fn load(model_dir: &Path, opts: NemoChonkEngineOptions) -> Result<Self, String> {
        Self::load_with_tokenizer(model_dir, TekkenTokenizer::from_dir(model_dir)?, opts)
    }

    /// [`Self::load`] with a tokenizer that does not come from `model_dir`.
    pub fn load_with_tokenizer(
        model_dir: &Path,
        tokenizer: TekkenTokenizer,
        opts: NemoChonkEngineOptions,
    ) -> Result<Self, String> {
        let config = NemoChonkConfig::from_dir(model_dir)?;
        let trained = config.mtp.as_ref().filter(|_| opts.load_mtp);
        let depth = match (trained, opts.draft_depth) {
            (None, _) => 0,
            (Some(_), Some(depth)) if (1..=MAX_DRAFT_DEPTH).contains(&depth) => depth,
            (Some(_), Some(depth)) => {
                return Err(format!(
                    "NemoChonk draft depth {depth} is outside 1..={MAX_DRAFT_DEPTH}"
                ))
            }
            (Some(mtp), None) => mtp.depth.clamp(1, MAX_DRAFT_DEPTH),
        };
        let with_mtp = depth > 0;
        let max_seq_len = opts.cuda.max_seq_len;
        let mut cuda = opts.cuda;
        cuda.verify_rows = 0;
        if with_mtp {
            let paged = cuda.use_vmm_kv && !vmm_disabled_by_env();
            cuda.verify_rows = 1 + depth;
            cuda.extra_resident_bytes +=
                NemoChonkMtpDrafter::planned_bytes(model_dir, max_seq_len, paged)?;
        }
        let target = NemoChonkCudaEngine::load(model_dir, cuda)?;
        let drafter = with_mtp
            .then(|| NemoChonkMtpDrafter::load(model_dir, &target))
            .transpose()?;
        let fingerprint = checkpoint_fingerprint(&config, false, with_mtp);
        let (bytes, store) = (opts.prefix_cache_bytes, opts.prefix_store);
        let cache = (bytes > 0 || store.is_some())
            .then(|| NemoChonkPrefixCache::new(bytes, fingerprint, store))
            .transpose()?;
        Ok(Self {
            layout: NemoChonkKvLayout::from_config(&config, max_seq_len, with_mtp)?,
            target,
            drafter,
            tokenizer,
            depth,
            shortlist: None,
            q4_head: None,
            fingerprint,
            cache,
            pages: page_table(max_seq_len),
            prefix: Vec::new(),
            round: None,
            round_logits: OnceLock::new(),
            stats: NemoChonkMtpStats::default(),
            broken: false,
        })
    }

    pub fn config(&self) -> &NemoChonkConfig {
        self.target.config()
    }

    pub fn tokenizer(&self) -> &TekkenTokenizer {
        &self.tokenizer
    }

    /// Whether the MTP drafter is loaded.
    pub fn has_mtp(&self) -> bool {
        self.drafter.is_some()
    }

    /// Tokens per draft; 0 without a drafter.
    pub fn draft_depth(&self) -> usize {
        self.depth
    }

    pub fn mtp_stats(&self) -> NemoChonkMtpStats {
        self.stats
    }

    /// Attention cache memory of the target and the drafter.
    pub fn vmm_stats(&self) -> VmmSlabStats {
        let target = self.target.vmm_stats();
        match &self.drafter {
            Some(drafter) => add_stats(target, drafter.vmm_stats()),
            None => target,
        }
    }

    /// Identifies the state layout that snapshots and checkpoints of this engine have.
    pub fn checkpoint_fingerprint(&self) -> [u8; 32] {
        self.fingerprint
    }

    /// Tokens the state holds.
    pub fn resident_tokens(&self) -> &[u32] {
        &self.prefix
    }

    /// Limits drafts to `token_ids` (ascending), which makes the drafter's LM head cheaper.
    /// `None` drafts from the whole vocabulary. The output does not depend on it: the target
    /// always verifies over the whole vocabulary. A shortlist replaces the Q4 draft head.
    pub fn set_shortlist(&mut self, token_ids: Option<&[u32]>) -> Result<(), String> {
        let drafter = self.drafter.as_ref();
        self.shortlist = match token_ids {
            None => None,
            Some(ids) => {
                let drafter = drafter.ok_or("a draft shortlist needs the MTP drafter")?;
                let ids = drafter.upload_shortlist(ids)?;
                self.q4_head = None;
                Some(ids)
            }
        };
        Ok(())
    }

    /// Drafts with a Q4 copy of the LM head over the whole vocabulary, quantized here on the
    /// GPU, or stops doing so. It replaces a shortlist. The output does not depend on it: the
    /// target always verifies with its own BF16 head.
    pub fn set_q4_draft_head(&mut self, enabled: bool) -> Result<(), String> {
        if !enabled {
            self.q4_head = None;
            return Ok(());
        }
        // The head depends on the weights alone, so one that exists is still right.
        if self.q4_head.is_none() {
            let drafter = self.drafter.as_ref();
            let drafter = drafter.ok_or("a Q4 draft head needs the MTP drafter")?;
            self.q4_head = Some(drafter.build_q4_head()?);
        }
        self.shortlist = None;
        Ok(())
    }

    /// Whether drafts come from the Q4 head.
    pub fn has_q4_draft_head(&self) -> bool {
        self.q4_head.is_some()
    }

    // ------------------------------------------------------------------------ steps

    /// Runs `f`, which changes the state, and refuses further steps if it fails.
    fn guarded<T>(&mut self, f: impl FnOnce(&mut Self) -> Result<T, String>) -> Result<T, String> {
        if self.broken {
            return Err("NemoChonk state is invalid after a failed step; reset first".into());
        }
        let result = f(self);
        self.broken = result.is_err();
        result
    }

    /// Commits what was consumed of the current round and drops the rest.
    fn settle(&mut self) -> Result<(), String> {
        self.round_logits.take();
        let Some(round) = self.round.take() else {
            return Ok(());
        };
        self.guarded(|e| e.commit(&round.tokens[..round.used]))
    }

    /// Commits `tokens`, the start of the last verify pass, in the target and the drafter.
    fn commit(&mut self, tokens: &[u32]) -> Result<(), String> {
        self.target.commit_verified(tokens.len())?;
        match &mut self.drafter {
            Some(drafter) => drafter.prefill_sync(tokens, self.target.hiddens_device_ptr()),
            None => Ok(()),
        }
    }

    /// Tokens to draft when at most `outputs` more predictions are useful. The first token of a
    /// sequence, or after a restore, has no hidden state to draft from.
    fn draft_len(&self, outputs: usize) -> usize {
        let room = self.target.max_seq_len() - self.prefix.len();
        if self.drafter.is_none() || !self.target.has_prediction() {
            return 0;
        }
        self.depth.min(outputs.min(room).saturating_sub(1))
    }

    fn draft(&mut self, anchor: u32, depth: usize) -> Result<Vec<u32>, String> {
        let drafter = self.drafter.as_mut().ok_or("no MTP drafter")?;
        let hidden = self.target.last_hidden_device_ptr();
        let head = match (&self.q4_head, &self.shortlist) {
            (Some(head), _) => DraftHeadRef::Q4(head),
            (None, Some(ids)) => DraftHeadRef::Shortlist(ids),
            (None, None) => DraftHeadRef::Full,
        };
        drafter.draft_chain_with_head(anchor, hidden, depth, head)
    }

    /// Feeds one token without drafting. Expects a settled state.
    fn plain_step(&mut self, token: u32) -> Result<u32, String> {
        self.target.check(&[token])?;
        self.guarded(|e| {
            let next = e.target.decode_step(token)?;
            if let Some(drafter) = &mut e.drafter {
                drafter.prefill_sync(&[token], e.target.last_hidden_device_ptr())?;
            }
            e.prefix.push(token);
            Ok(next)
        })
    }

    // ------------------------------------------------------------------- generation

    /// Makes the longest available prefix of `prompt` resident, from the current state or a
    /// host snapshot, and returns its length. At least one prompt token is left to run.
    pub fn prepare_prompt(&mut self, prompt: &[u32]) -> Result<usize, String> {
        let resident = self.prefix_reuse_len(prompt);
        let stored = self.cache.as_ref().and_then(|cache| cache.best(prompt));
        if let Some((index, tokens)) = stored.filter(|&(_, tokens)| tokens > resident) {
            self.restore_snapshot(index)?;
            return Ok(tokens);
        }
        if resident == 0 {
            self.reset_caches()?;
        }
        Ok(resident)
    }

    /// Generates up to `max_new_tokens` after `prompt`, reusing what [`Self::prepare_prompt`]
    /// finds, and speculating if the drafter is loaded. `on_tokens` may return `false` to stop.
    ///
    /// Greedy output equals plain decoding token for token. Sampled tokens follow the target's
    /// distribution exactly, penalties and truncations included, but a seed draws other tokens
    /// than it would without the drafter.
    pub fn generate_speculative(
        &mut self,
        prompt: &[u32],
        max_new_tokens: usize,
        sampling: &SamplingParams,
        on_tokens: &mut dyn FnMut(&[u32]) -> bool,
    ) -> Result<GenOutput, String> {
        if prompt.is_empty() {
            return Err("prompt cannot be empty".into());
        }
        let started = Instant::now();
        let (resident, rest) = prompt.split_at(self.prepare_prompt(prompt)?);
        if sampling.is_greedy() || self.drafter.is_none() {
            return generate_stream_after(
                self,
                resident,
                rest,
                max_new_tokens,
                sampling,
                on_tokens,
            );
        }
        self.prefill(rest)?;
        self.sample_speculative(prompt, max_new_tokens, sampling, on_tokens, started)
    }

    /// The sampled decode loop after the prompt.
    fn sample_speculative(
        &mut self,
        prompt: &[u32],
        max_new_tokens: usize,
        sampling: &SamplingParams,
        on_tokens: &mut dyn FnMut(&[u32]) -> bool,
        started: Instant,
    ) -> Result<GenOutput, String> {
        let vocab = self.vocab_size();
        let limit = max_new_tokens.min(self.remaining_output_tokens());
        let mut rng = Rng::from_seed(sampling.seed);
        let mut history = sampling.history(prompt);
        let mut scratch = SamplingScratch::default();
        let logits = self.target.logits();
        let probs = scratch.target_probs(sampling, logits, vocab, &history, &[]);
        let mut next = verify_row(probs, None, &mut rng);
        let prefill_ms = started.elapsed().as_secs_f64() * 1000.0;

        let decode = Instant::now();
        let mut generated: Vec<u32> = Vec::new();
        // `next` is chosen but neither reported nor fed back yet.
        let mut open = limit > 0;
        if open {
            history.push(next);
            generated.push(next);
            open = on_tokens(&[next]) && next != EOS_TOKEN_ID && limit > 1;
        }
        while open && self.prefix.len() < self.target.max_seq_len() {
            let depth = self.draft_len(limit - generated.len());
            if depth == 0 {
                self.plain_step(next)?;
                let logits = self.target.logits();
                let probs = scratch.target_probs(sampling, logits, vocab, &history, &[]);
                next = verify_row(probs, None, &mut rng);
                history.push(next);
                generated.push(next);
                open = on_tokens(&[next]) && next != EOS_TOKEN_ID && generated.len() < limit;
                continue;
            }
            let (tokens, rows) = self.guarded(|e| {
                let mut tokens = vec![next];
                tokens.extend(e.draft(next, depth)?);
                let rows = e.target.forward_verify_batch(&tokens)?;
                Ok((tokens, rows))
            })?;
            let (mut used, mut accepted) = (0, 0);
            for logits in &rows {
                used += 1;
                let draft = tokens.get(used).copied();
                let probs = scratch.target_probs(sampling, logits, vocab, &history, &[]);
                next = verify_row(probs, draft, &mut rng);
                accepted += usize::from(draft == Some(next));
                history.push(next);
                generated.push(next);
                open = on_tokens(&[next]) && next != EOS_TOKEN_ID && generated.len() < limit;
                if !open || draft != Some(next) {
                    break;
                }
            }
            self.guarded(|e| e.commit(&tokens[..used]))?;
            self.prefix.extend(&tokens[..used]);
            self.stats.record(depth, accepted);
        }
        let decode_ms = decode.elapsed().as_secs_f64() * 1000.0;
        let decode_tok_s = if generated.len() > 1 && decode_ms > 0.0 {
            (generated.len() - 1) as f64 / (decode_ms / 1000.0)
        } else {
            0.0
        };
        Ok(GenOutput {
            token_ids: generated,
            prefill_ms,
            decode_ms,
            decode_tok_s,
        })
    }

    // ------------------------------------------------------ snapshots and checkpoints

    pub fn prefix_cache(&self) -> Option<&NemoChonkPrefixCache> {
        self.cache.as_ref()
    }

    /// Keeps a host snapshot of the current state for later prompts that extend it.
    pub fn store_prefix(&mut self) -> Result<(), String> {
        self.settle_for_reading()?;
        let (mut device, cache, prefix) = self.device();
        let cache = cache.ok_or("the NemoChonk prefix cache is off")?;
        let fingerprint = device.fingerprint;
        device.prepare_save(prefix.len())?;
        cache.put(NemoChonkSnapshot::capture(&device, prefix, fingerprint)?)
    }

    fn restore_snapshot(&mut self, index: usize) -> Result<(), String> {
        self.begin_restore();
        let (mut device, cache, _) = self.device();
        let restored = cache
            .ok_or_else(|| "the NemoChonk prefix cache is off".to_string())
            .and_then(|cache| cache.restore(index, &mut device));
        let restored = restored.map(|(tokens, _)| tokens);
        self.end_restore(restored).map(|_| ())
    }

    /// Saves the current state to `store` as a `.bssd` v2 checkpoint. Pages that an earlier
    /// save of the same sequence wrote are reused.
    pub fn save_v2_checkpoint(
        &mut self,
        store: &mut V2Store,
        parent: Option<CkptId>,
        tag: Option<&str>,
        sampler: Option<SamplerWire>,
        tier: GuaranteeTier,
    ) -> Result<V2SaveReport, String> {
        self.settle_for_reading()?;
        self.with_adapter(sampler, |adapter, _| {
            store
                .save(adapter, parent, tag, tier)
                .map_err(|e| e.to_string())
        })
    }

    /// Replaces the current state with a checkpoint of `store`. The checkpoint holds no logits,
    /// so feed at least one more token. If this fails, the engine is reset.
    pub fn restore_v2_checkpoint(
        &mut self,
        store: &V2Store,
        selector: V2Selector<'_>,
        min_tier: GuaranteeTier,
    ) -> Result<V2RestoreReport, String> {
        self.restore_with(|adapter, _| {
            store
                .restore_by_selector(selector, adapter, min_tier, false)
                .map_err(|e| e.to_string())
        })
    }

    /// [`Self::save_v2_checkpoint`] to the store behind the prefix cache; `None` without one.
    pub fn save_prefix_checkpoint(&mut self, tag: &str) -> Result<Option<V2SaveReport>, String> {
        self.settle_for_reading()?;
        self.with_adapter(None, |adapter, cache| {
            cache.map_or(Ok(None), |cache| cache.save_l2(adapter, Some(tag)))
        })
    }

    /// [`Self::restore_v2_checkpoint`] from the store behind the prefix cache.
    pub fn restore_prefix_checkpoint(&mut self, tag: &str) -> Result<V2RestoreReport, String> {
        self.restore_with(|adapter, cache| {
            let cache = cache.ok_or("the NemoChonk prefix cache is off")?;
            cache.restore_l2(adapter, tag)
        })
    }

    fn settle_for_reading(&mut self) -> Result<(), String> {
        self.settle()?;
        if self.broken {
            return Err("NemoChonk state is invalid after a failed step; reset first".into());
        }
        if self.prefix.is_empty() {
            return Err("there is no NemoChonk state to save".into());
        }
        Ok(())
    }

    /// The state of both models as one device, and the parts that go with it.
    fn device(&mut self) -> (EngineState<'_>, Option<&mut NemoChonkPrefixCache>, &[u32]) {
        let device = EngineState {
            target: &mut self.target,
            drafter: self.drafter.as_mut(),
            layout: &self.layout,
            fingerprint: self.fingerprint,
        };
        (device, self.cache.as_mut(), &self.prefix)
    }

    fn with_adapter<T>(
        &mut self,
        sampler: Option<SamplerWire>,
        f: impl FnOnce(
            &mut NemoChonkHybridAdapter<EngineState<'_>>,
            Option<&mut NemoChonkPrefixCache>,
        ) -> Result<T, String>,
    ) -> Result<T, String> {
        let identity = NemoChonkCompatIdentity {
            exec_mode: ExecModeWire::Exact,
            fp8_trunk: false,
            sm_arch_code: SM_ARCH_CODE,
            adapter_fp: [0; 16],
            runtime_build_sha256: runtime_build_sha256(),
        };
        let config = self.target.config().clone();
        // Until the adapter gives them back, no page counts as stored.
        let pages = std::mem::replace(&mut self.pages, page_table(self.layout.max_seq_len));
        let (mut device, cache, prefix) = self.device();
        device.prepare_save(prefix.len())?;
        let prefix = prefix.to_vec();
        let mut adapter = NemoChonkHybridAdapter::new(device, &config, &identity, prefix, pages)?;
        adapter.set_sampler(sampler);
        let result = f(&mut adapter, cache);
        self.pages = adapter.into_page_meta();
        result
    }

    fn restore_with(
        &mut self,
        f: impl FnOnce(
            &mut NemoChonkHybridAdapter<EngineState<'_>>,
            Option<&mut NemoChonkPrefixCache>,
        ) -> Result<V2RestoreReport, String>,
    ) -> Result<V2RestoreReport, String> {
        self.begin_restore();
        let report = self.with_adapter(None, f);
        let tokens = match &report {
            Ok(report) => Ok(report.committed_tokens.clone()),
            Err(e) => Err(e.clone()),
        };
        self.end_restore(tokens)?;
        report
    }

    /// Forgets the current sequence, whose state a restore overwrites.
    fn begin_restore(&mut self) {
        self.round = None;
        self.round_logits.take();
        self.prefix.clear();
        self.pages.reset_all();
        self.broken = true;
    }

    /// Adopts the restored sequence, or resets the engine if there is none.
    fn end_restore(&mut self, tokens: Result<Vec<u32>, String>) -> Result<(), String> {
        let adopted = tokens.and_then(|tokens| {
            if self.target.pos() != tokens.len() {
                return Err("the restored NemoChonk state is incomplete".into());
            }
            if let Some(drafter) = &mut self.drafter {
                drafter.resume(tokens.len())?;
            }
            Ok(tokens)
        });
        match adopted {
            Ok(tokens) => {
                self.prefix = tokens;
                self.broken = false;
                Ok(())
            }
            Err(e) => match self.reset_caches() {
                Ok(()) => Err(e),
                Err(reset) => Err(format!("{e}; then the reset failed: {reset}")),
            },
        }
    }
}

fn page_table(max_seq_len: usize) -> PageMetaTable {
    PageMetaTable::new(max_seq_len.div_ceil(NEMOCHONK_PAGE_TOKENS))
}

fn add_stats(a: VmmSlabStats, b: VmmSlabStats) -> VmmSlabStats {
    VmmSlabStats {
        reserved_bytes: a.reserved_bytes + b.reserved_bytes,
        committed_bytes: a.committed_bytes + b.committed_bytes,
        peak_committed_bytes: a.peak_committed_bytes + b.peak_committed_bytes,
        commit_calls: a.commit_calls + b.commit_calls,
        shrink_calls: a.shrink_calls + b.shrink_calls,
        granules_committed: a.granules_committed + b.granules_committed,
        granules_released: a.granules_released + b.granules_released,
    }
}

impl BareModelEngine for NemoChonkEngine {
    fn model_type(&self) -> &'static str {
        "mistral_large5"
    }

    fn eos_token_id(&self) -> u32 {
        EOS_TOKEN_ID
    }

    fn vocab_size(&self) -> usize {
        self.target.vocab_size()
    }

    fn max_seq_len(&self) -> usize {
        self.target.max_seq_len()
    }

    fn pos(&self) -> usize {
        self.prefix.len()
    }

    fn reset_caches(&mut self) -> Result<(), String> {
        self.broken = true;
        self.round = None;
        self.round_logits.take();
        self.prefix.clear();
        self.pages.reset_all();
        self.target.reset_caches()?;
        if let Some(drafter) = &mut self.drafter {
            drafter.reset()?;
        }
        self.broken = false;
        Ok(())
    }

    fn prefix_reuse_len(&self, prompt: &[u32]) -> usize {
        let extends = prompt.len() > self.prefix.len() && prompt.starts_with(&self.prefix);
        if extends && !self.broken {
            self.prefix.len()
        } else {
            0
        }
    }

    fn prefill(&mut self, tokens: &[u32]) -> Result<u32, String> {
        if tokens.is_empty() {
            return Err("prefill needs at least one token".into());
        }
        self.settle()?;
        self.target.check(tokens)?;
        self.guarded(|e| {
            let mut next = None;
            let chunks = tokens.len().div_ceil(PREFILL_ROWS);
            for (i, chunk) in tokens.chunks(PREFILL_ROWS).enumerate() {
                next = e.target.prefill_chunk(chunk, i + 1 == chunks)?;
                if let Some(drafter) = &mut e.drafter {
                    drafter.prefill_sync(chunk, e.target.hiddens_device_ptr())?;
                }
                e.prefix.extend(chunk);
            }
            next.ok_or_else(|| "prefill made no prediction".into())
        })
    }

    fn decode_step(&mut self, token: u32) -> Result<u32, String> {
        self.settle()?;
        self.plain_step(token)
    }

    fn greedy_step(&mut self, token: u32, remaining: usize) -> Result<u32, String> {
        if let Some(next) = self.round.as_mut().and_then(|round| round.advance(token)) {
            self.round_logits.take();
            self.prefix.push(token);
            return Ok(next);
        }
        self.settle()?;
        let depth = self.draft_len(remaining);
        if depth == 0 {
            return self.plain_step(token);
        }
        self.target.check(&[token])?;
        self.guarded(|e| {
            let drafts = e.draft(token, depth)?;
            let tokens: Vec<u32> = std::iter::once(token).chain(drafts).collect();
            let greedy = e.target.forward_verify_greedy(&tokens)?;
            let round = Round::new(token, &tokens[1..], greedy);
            e.stats.record(depth, round.tokens.len() - 1);
            let next = round.next[0];
            e.round = Some(round);
            e.prefix.push(token);
            Ok(next)
        })
    }

    fn sync_logits(&mut self) -> Result<(), String> {
        if let Some(round) = &self.round {
            if self.round_logits.get().is_none() {
                self.round_logits = OnceLock::from(self.target.verify_logits(round.used - 1)?);
            }
        }
        Ok(())
    }

    /// # Panics
    /// If the copy from the device fails, which means that the device is lost.
    fn logits(&self) -> &[f32] {
        match &self.round {
            Some(round) => self.round_logits.get_or_init(|| {
                self.target
                    .verify_logits(round.used - 1)
                    .expect("NemoChonk logits copy failed")
            }),
            None => self.target.logits(),
        }
    }

    fn logits_mut(&mut self) -> Option<&mut [f32]> {
        self.logits();
        match &self.round {
            Some(_) => self.round_logits.get_mut().map(Vec::as_mut_slice),
            None => Some(self.target.logits_mut()),
        }
    }
}

/// The checkpointed state of the target and the drafter. The drafter's planes come last, as in
/// [`NemoChonkKvLayout`]; its cache has one row less than the target's, so the last row saved is
/// a placeholder.
struct EngineState<'a> {
    target: &'a mut NemoChonkCudaEngine,
    drafter: Option<&'a mut NemoChonkMtpDrafter>,
    layout: &'a NemoChonkKvLayout,
    fingerprint: [u8; 32],
}

impl EngineState<'_> {
    /// Makes the drafter's planes readable for all `tokens` the target holds.
    fn prepare_save(&mut self, tokens: usize) -> Result<(), String> {
        match &mut self.drafter {
            Some(drafter) => drafter.prepare_save(tokens),
            None => Ok(()),
        }
    }

    /// Which of the drafter's planes `plane` is, if it is one.
    fn drafter_plane(&self, plane: usize) -> Option<usize> {
        plane.checked_sub(2 * self.layout.num_dsa)
    }
}

impl NemoChonkStateDevice for EngineState<'_> {
    fn layout(&self) -> &NemoChonkKvLayout {
        self.layout
    }

    fn fingerprint(&self) -> [u8; 32] {
        self.fingerprint
    }

    fn commit_through(&mut self, token_count: usize) -> Result<(), String> {
        if let Some(drafter) = &mut self.drafter {
            drafter.map_rows(token_count)?;
        }
        self.target.commit_through(token_count)
    }

    fn mapped_tokens(&self) -> usize {
        let target = self.target.mapped_tokens();
        let drafter = self.drafter.as_ref().map(|d| d.mapped_rows());
        drafter.map_or(target, |rows| rows.min(target))
    }

    fn read_plane(
        &self,
        plane: usize,
        start_token: usize,
        tokens: usize,
        dst: &mut [u8],
    ) -> Result<(), String> {
        match (self.drafter_plane(plane), &self.drafter) {
            (Some(plane), Some(drafter)) => drafter.read_plane(plane, (start_token, tokens), dst),
            _ => self.target.read_plane(plane, start_token, tokens, dst),
        }
    }

    fn write_plane(
        &mut self,
        plane: usize,
        start_token: usize,
        tokens: usize,
        src: &[u8],
    ) -> Result<(), String> {
        match (self.drafter_plane(plane), &mut self.drafter) {
            (Some(plane), Some(drafter)) => drafter.write_plane(plane, (start_token, tokens), src),
            _ => self.target.write_plane(plane, start_token, tokens, src),
        }
    }

    fn snapshot_gdp(&self) -> Result<NemoChonkGdpSnapshot, String> {
        self.target.snapshot_gdp()
    }

    fn restore_gdp(&mut self, snap: &NemoChonkGdpSnapshot) -> Result<(), String> {
        self.target.restore_gdp(snap)
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::nemochonk_cuda::tests::realdims_dir;
    use crate::prefix_cache::ssd_cache::v2_store::V2StoreConfig;

    /// The tokenizer of a synthetic checkpoint. The generator names the fields of the special
    /// tokens, and counts the vocabulary, differently from the published `tekken.json`.
    pub(crate) fn synth_tokenizer(dir: &Path) -> TekkenTokenizer {
        let mut file = crate::nemochonk_cuda::read_json(&dir.join("tekken.json")).unwrap();
        for special in file["special_tokens"].as_array_mut().unwrap() {
            let special = special.as_object_mut().unwrap();
            for (from, to) in [("id", "rank"), ("token", "token_str")] {
                if let Some(value) = special.remove(from) {
                    special.insert(to.into(), value);
                }
            }
        }
        let specials = file["special_tokens"].as_array().unwrap().len();
        let regular = file["vocab"].as_array().unwrap().len();
        file["config"]["num_vocab_tokens"] = (specials + regular).into();
        TekkenTokenizer::from_json(&file.to_string()).unwrap()
    }

    #[test]
    fn nemochonk_round_answers_only_the_predicted_tokens() {
        // The target agrees with 6 and 7, then wants 9 instead of 8.
        let mut round = Round::new(5, &[6, 7, 8], vec![6, 7, 9, 1]);
        assert_eq!(round.tokens, [5, 6, 7]);
        assert_eq!((round.next[0], round.used), (6, 1));
        assert_eq!(round.advance(6), Some(7));
        assert_eq!(round.advance(7), Some(9));
        // The target's own token is not verified yet.
        assert_eq!(round.advance(9), None);
        assert_eq!(round.used, 3);
    }

    #[test]
    fn nemochonk_round_keeps_what_was_consumed_when_the_caller_diverges() {
        let mut round = Round::new(5, &[6, 7], vec![6, 7, 8]);
        assert_eq!(round.advance(6), Some(7));
        assert_eq!(round.advance(4), None);
        assert_eq!(&round.tokens[..round.used], [5, 6]);
    }

    #[test]
    fn nemochonk_mtp_stats_average_over_rounds() {
        let mut stats = NemoChonkMtpStats::default();
        assert_eq!(stats.mean_accepted_per_round(), 0.0);
        stats.record(3, 3);
        stats.record(3, 0);
        assert_eq!((stats.drafted_tokens, stats.accepted_tokens), (6, 3));
        assert_eq!(stats.mean_accepted_per_round(), 1.5);
    }

    /// Everything `load` reads on the host, and the checkpoint layout against the caches'.
    #[test]
    #[ignore = "requires the synthetic checkpoint"]
    fn nemochonk_engine_host_side_loads_realdims() {
        use crate::nemochonk_cuda::{read_json, Config};
        let dir = realdims_dir();
        let config = NemoChonkConfig::from_dir(&dir).unwrap();
        let tokenizer = synth_tokenizer(&dir);
        assert_eq!(tokenizer.vocab_size(), config.vocab_size);
        assert_ne!(
            checkpoint_fingerprint(&config, false, true),
            checkpoint_fingerprint(&config, false, false)
        );
        let params = read_json(&dir.join("params.json")).unwrap();
        let [kv, index] = Config::parse(&params).unwrap().cache_row_bytes();
        let [mtp_kv, mtp_index] = Config::parse_mtp(&params).unwrap().0.cache_row_bytes();
        let layout = NemoChonkKvLayout::from_config(&config, 1024, true).unwrap();
        let mut rows = [vec![kv; layout.num_dsa], vec![index; layout.num_dsa]].concat();
        rows.extend([mtp_kv, mtp_index]);
        assert_eq!(layout.plane_row_bytes(), rows);
    }

    // --- GPU ---

    fn load(load_mtp: bool, prefix_cache_bytes: usize) -> NemoChonkEngine {
        let use_cuda_graph = NemoChonkCudaOptions::default().use_cuda_graph;
        load_with(load_mtp, prefix_cache_bytes, use_cuda_graph)
    }

    fn load_with(
        load_mtp: bool,
        prefix_cache_bytes: usize,
        use_cuda_graph: bool,
    ) -> NemoChonkEngine {
        let opts = NemoChonkEngineOptions {
            cuda: NemoChonkCudaOptions {
                max_seq_len: 1024,
                use_cuda_graph,
                ..Default::default()
            },
            load_mtp,
            prefix_cache_bytes,
            ..Default::default()
        };
        let dir = realdims_dir();
        NemoChonkEngine::load_with_tokenizer(&dir, synth_tokenizer(&dir), opts).unwrap()
    }

    fn prompt(n: u32) -> Vec<u32> {
        (0..n).map(|i| (i * 41 + 7) % 512).collect()
    }

    fn generate(
        engine: &mut NemoChonkEngine,
        prompt: &[u32],
        sampling: &SamplingParams,
    ) -> Vec<u32> {
        let out = engine.generate_speculative(prompt, 48, sampling, &mut |_| true);
        out.unwrap().token_ids
    }

    /// Greedy, and sampled where only one token is possible, with drafts of every kind: the
    /// drafter's own, and single-token shortlists that the target does choose now and then.
    #[test]
    #[ignore = "requires GB10 GPU"]
    fn nemochonk_engine_speculation_is_lossless_realdims() {
        let (mut plain, mut mtp) = (load(false, 0), load(true, 0));
        let greedy = SamplingParams::default();
        let penalized = SamplingParams {
            repetition_penalty: 1.3,
            ..Default::default()
        };
        let top1 = SamplingParams {
            temperature: 1.0,
            top_k: 1,
            seed: Some(3),
            ..Default::default()
        };
        for n in [1, 7, 60, 530] {
            let prompt = prompt(n);
            let want = generate(&mut plain, &prompt, &greedy);
            let want_penalized = generate(&mut plain, &prompt, &penalized);
            let mut shortlists = vec![None];
            shortlists.extend(want.iter().take(4).map(|&t| Some([t])));
            for ids in shortlists {
                mtp.set_shortlist(ids.as_ref().map(|ids| &ids[..])).unwrap();
                assert_eq!(generate(&mut mtp, &prompt, &greedy), want, "{n} {ids:?}");
                assert_eq!(
                    generate(&mut mtp, &prompt, &top1),
                    want,
                    "{n} {ids:?} top-1"
                );
                let got = generate(&mut mtp, &prompt, &penalized);
                assert_eq!(got, want_penalized, "{n} {ids:?} penalized");
            }
        }
        let stats = mtp.mtp_stats();
        eprintln!(
            "{stats:?}, {:.3} accepted per round",
            stats.mean_accepted_per_round()
        );
        assert!(stats.accepted_tokens > 0, "no draft was ever accepted");
    }

    /// Drafting with the Q4 head changes no token, with and without captured graphs, and also
    /// right after another head was in use.
    #[test]
    #[ignore = "requires GB10 GPU"]
    fn nemochonk_engine_q4_draft_head_is_lossless_realdims() {
        let mut plain = load(false, 0);
        assert!(plain.set_q4_draft_head(true).is_err());
        assert!(!plain.has_q4_draft_head());
        let greedy = SamplingParams::default();
        let prompts = [1, 7, 60, 530].map(prompt);
        let want = prompts
            .each_ref()
            .map(|prompt| generate(&mut plain, prompt, &greedy));
        for use_cuda_graph in [false, true] {
            let mut mtp = load_with(true, 0, use_cuda_graph);
            let mut q4_rounds = 0;
            for (prompt, want) in prompts.iter().zip(&want) {
                let label = format!("graph={use_cuda_graph}, {} prompt tokens", prompt.len());
                mtp.set_q4_draft_head(true).unwrap();
                assert!(mtp.has_q4_draft_head() && mtp.shortlist.is_none());
                let before = mtp.mtp_stats().rounds;
                assert_eq!(&generate(&mut mtp, prompt, &greedy), want, "{label}: Q4");
                q4_rounds += mtp.mtp_stats().rounds - before;

                mtp.set_shortlist(Some(&want[..1])).unwrap();
                assert!(!mtp.has_q4_draft_head() && mtp.shortlist.is_some());
                let got = generate(&mut mtp, prompt, &greedy);
                assert_eq!(&got, want, "{label}: shortlist");

                mtp.set_q4_draft_head(true).unwrap();
                assert_eq!(
                    &generate(&mut mtp, prompt, &greedy),
                    want,
                    "{label}: Q4 again"
                );

                mtp.set_q4_draft_head(false).unwrap();
                assert!(!mtp.has_q4_draft_head() && mtp.shortlist.is_none());
                assert_eq!(&generate(&mut mtp, prompt, &greedy), want, "{label}: BF16");
            }
            eprintln!("graph={use_cuda_graph}: {:?}", mtp.mtp_stats());
            assert!(q4_rounds > 0, "graph={use_cuda_graph}: nothing was drafted");
        }
    }

    /// The logits and the position follow the consumed tokens, also in the middle of a round,
    /// and leaving a round for another token continues like plain decoding.
    #[test]
    #[ignore = "requires GB10 GPU"]
    fn nemochonk_engine_can_leave_a_round_realdims() {
        let (mut plain, mut mtp) = (load(false, 0), load(true, 0));
        let prompt = prompt(12);
        for leave_after in 0..6 {
            for engine in [&mut plain, &mut mtp] {
                engine.reset_caches().unwrap();
            }
            let mut next = plain.prefill(&prompt).unwrap();
            assert_eq!(mtp.prefill(&prompt).unwrap(), next);
            for step in 0..12 {
                if step == leave_after {
                    next = (next + 1) % 512;
                }
                let want = plain.decode_step(next).unwrap();
                assert_eq!(mtp.greedy_step(next, 20).unwrap(), want);
                assert_eq!(mtp.pos(), plain.pos());
                mtp.sync_logits().unwrap();
                assert!(
                    mtp.logits() == plain.logits(),
                    "leave {leave_after}, step {step}"
                );
                next = want;
            }
        }
    }

    /// Host snapshots and disk checkpoints continue bit for bit, across page boundaries, and
    /// drafting works from them.
    #[test]
    #[ignore = "requires GB10 GPU"]
    fn nemochonk_engine_checkpoints_continue_bitwise_realdims() {
        let dir = std::env::temp_dir().join(format!("nemochonk-engine-v2-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let mut store = V2Store::open_with_config(V2StoreConfig {
            dir: dir.clone(),
            ..Default::default()
        })
        .unwrap();
        for with_mtp in [false, true] {
            let mut engine = load(with_mtp, 64 << 20);
            let run = |engine: &mut NemoChonkEngine| {
                let mut out = vec![(engine.decode_step(9).unwrap(), engine.logits().to_vec())];
                for left in (0..12).rev() {
                    let next = engine.greedy_step(out[out.len() - 1].0, left + 1).unwrap();
                    engine.sync_logits().unwrap();
                    out.push((next, engine.logits().to_vec()));
                }
                out
            };
            let tokens = prompt(145);
            let mut parent = None;
            let mut saved = Vec::new();
            for (from, to) in [(0, 5), (5, 64), (64, 81), (81, 145)] {
                engine.prefill(&tokens[from..to]).unwrap();
                engine.store_prefix().unwrap();
                let tag = format!("mtp-{with_mtp}-{to}");
                let tier = GuaranteeTier::BitwiseContinuation;
                let sampler = SamplerWire {
                    rng_algo: crate::prefix_cache::ssd_cache::format::RngAlgo::SplitMix64,
                    rng_state: 0,
                    initial_seed: None,
                    temperature_bits: 0.0f32.to_bits(),
                    top_p_bits: 1.0f32.to_bits(),
                    top_k: 0,
                    presence_penalty_bits: 0.0f32.to_bits(),
                    repetition_penalty_bits: 1.0f32.to_bits(),
                    prompt_len: to as u32,
                    history_enabled: false,
                    prompt_only_tokens: Vec::new(),
                    generated_tokens: Vec::new(),
                };
                let report = engine
                    .save_v2_checkpoint(&mut store, parent, Some(&tag), Some(sampler), tier)
                    .unwrap();
                assert_eq!(report.reused_pages, from / 64, "{tag}");
                assert_eq!(report.written_pages, to / 64 - from / 64, "{tag}");
                parent = Some(report.ckpt_id);
                saved.push((to, tag));
            }
            let mut fresh = load(with_mtp, 0);
            for (n, tag) in &saved {
                fresh.reset_caches().unwrap();
                for (from, to) in [(0, 5), (5, 64), (64, 81), (81, 145)] {
                    if to <= *n {
                        fresh.prefill(&tokens[from..to]).unwrap();
                    }
                }
                let want = run(&mut fresh);

                engine.reset_caches().unwrap();
                let selector = V2Selector::Tag(tag);
                let tier = GuaranteeTier::BitwiseContinuation;
                let report = engine
                    .restore_v2_checkpoint(&store, selector, tier)
                    .unwrap();
                assert_eq!(report.restored_tokens, *n);
                assert_eq!(engine.resident_tokens(), &tokens[..*n]);
                assert!(run(&mut engine) == want, "{tag}: checkpoint");

                let longer = [&tokens[..*n], &[9]].concat();
                assert_eq!(engine.prepare_prompt(&longer).unwrap(), *n);
                assert!(run(&mut engine) == want, "{tag}: snapshot");
            }
            let missing = V2Selector::Tag("missing");
            let failed = engine.restore_v2_checkpoint(&store, missing, GuaranteeTier::KvRestore);
            assert!(failed.is_err());
            assert_eq!(engine.pos(), 0);
            engine.prefill(&tokens[..5]).unwrap();
        }
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
