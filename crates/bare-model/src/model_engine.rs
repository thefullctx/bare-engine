//! Model-agnostic engine interface and generation loop.
//!
//! Inkling, Qwen3 MoE, Qwen3.5 text and Qwen4 implement `BareModelEngine`.
//! `SpecTargetEngine` is the narrower surface a neural drafter (DFlash2) needs from the
//! target it speculates for; `InklingEngine` implements it today and the Qwen4 engine
//! implements the same trait.

use std::path::Path;
use std::time::Instant;

use bare_cuda::dflash2_kernels::Dflash2Kernels;
use bare_cuda::fp8_kernels::Fp8DenseKernels;
use bare_cuda::kernels::InklingKernels;
use bare_cuda::{CudaContext, CudaStream, DeviceBuffer};

use crate::engine::{argmax_f32, AcceptOutcome, GenOutput, InklingEngine};
use crate::qwen3_moe::Qwen3MoeEngine;
use crate::sampling::{Rng, SamplingParams, TokenHistory};

pub trait BareModelEngine {
    /// `model_type` from config.json.
    fn model_type(&self) -> &'static str;
    fn eos_token_id(&self) -> u32;
    fn is_stop_token(&self, token: u32) -> bool {
        token == self.eos_token_id()
    }
    /// Vocabulary entries that may be sampled (excludes padding rows).
    fn vocab_size(&self) -> usize;
    fn max_seq_len(&self) -> usize;
    /// Number of successfully committed input tokens.
    fn pos(&self) -> usize;
    /// With a consumed-input KV limit, the last resident row still predicts one token.
    fn remaining_output_tokens(&self) -> usize {
        self.max_seq_len().saturating_sub(self.pos()).saturating_add(1)
    }
    fn reset_caches(&mut self) -> Result<(), String>;
    /// Prompt tokens already resident that a request may skip (0 = reset required).
    fn prefix_reuse_len(&self, prompt: &[u32]) -> usize;
    /// Runs `tokens` after the current position; returns the greedy next token.
    /// `logits()` then holds the next-token distribution.
    fn prefill(&mut self, tokens: &[u32]) -> Result<u32, String>;
    /// Feeds one token; returns the greedy next token and updates `logits()`.
    fn decode_step(&mut self, token: u32) -> Result<u32, String>;
    /// Configure an optional greedy accelerator before the first prompt chunk.
    fn prepare_generation(&mut self, _greedy: bool) {}
    /// Return one verified prediction, leaving the cursor at the consumed input.
    fn greedy_step(&mut self, token: u32, _remaining: usize) -> Result<u32, String> {
        self.decode_step(token)
    }
    /// Logits of the most recent `prefill` / `decode_step`.
    fn logits(&self) -> &[f32];
    /// Mutable host logits when an engine can mask its row in place. `None` asks the
    /// generation loop to use its reusable scratch row instead.
    #[doc(hidden)]
    fn logits_mut(&mut self) -> Option<&mut [f32]> {
        None
    }
    /// Make `logits` describe the last `greedy_step`, for engines that leave them on the device.
    fn sync_logits(&mut self) -> Result<(), String> {
        Ok(())
    }
}

/// Restricts generation to tokens that a protocol or grammar allows.
pub trait TokenGuide {
    /// `allows` accepts every token while this is false.
    fn restricts(&self) -> bool;
    fn allows(&self, token: u32) -> bool;
    /// Set the logits of disallowed tokens to negative infinity.
    fn mask(&mut self, logits: &mut [f32]) -> Result<(), String>;
    /// Returns false once the output is complete.
    fn accept(&mut self, token: u32) -> Result<bool, String>;
}

/// Receives each prefill chunk's taps: `(engine, base_pos, taps_bf16_ptr, count)`.
pub type TapSink<'a> = dyn FnMut(&dyn SpecTargetEngine, usize, u64, usize) -> Result<(), String> + 'a;

fn shortlist_gather_geometry(
    count: usize,
    width_bytes: usize,
) -> Result<(usize, i32, i32), String> {
    let size = count
        .checked_mul(width_bytes)
        .ok_or("shortlist allocation overflows")?;
    if width_bytes == 0
        || !width_bytes.is_multiple_of(4)
        || u32::try_from(size / 4).is_err()
    {
        return Err("shortlist head row geometry is unsupported".into());
    }
    let count = i32::try_from(count).map_err(|_| "shortlist row count is too large".to_string())?;
    let width_words = i32::try_from(width_bytes / 4)
        .map_err(|_| "shortlist row width is too large".to_string())?;
    Ok((size, count, width_words))
}

/// Opaque identity of the BF16 target head a shortlist is attached to.
///
/// The pointer is private so callers compare identities rather than handling CUDA addresses.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct SpecTargetBf16HeadId(u64);

/// Opaque identity of the FP8 target head a shortlist is attached to.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct SpecTargetFp8HeadId {
    weights: u64,
    scales: u64,
}

/// The target head from which an attached shortlist was built.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum SpecTargetHeadSourceId {
    Bf16(SpecTargetBf16HeadId),
    Fp8(SpecTargetFp8HeadId),
}

/// A target-owned head or a drafter-owned device buffer used as a gather source.
pub(crate) enum SpecTargetHeadSource<'a> {
    Bf16,
    Fp8Weights,
    Fp8Scales,
    Device(&'a DeviceBuffer),
}

/// CUDA boundary for target-head operations needed by a speculative drafter.
///
/// The view borrows the target's context, stream, and weights. Raw CUDA addresses stay inside
/// this type; callers pass typed device buffers and opaque head identities instead.
#[doc(hidden)]
pub struct SpecTargetHead<'a> {
    ctx: &'a CudaContext,
    stream: &'a CudaStream,
    bf16: u64,
    fp8: Option<(u64, u64)>,
    fp8_kernels: Option<&'a Fp8DenseKernels>,
}

impl<'a> SpecTargetHead<'a> {
    pub(crate) fn new(
        ctx: &'a CudaContext,
        stream: &'a CudaStream,
        bf16: u64,
        fp8: Option<(u64, u64)>,
        fp8_kernels: Option<&'a Fp8DenseKernels>,
    ) -> Self {
        Self {
            ctx,
            stream,
            bf16,
            fp8,
            fp8_kernels,
        }
    }

    pub(crate) fn bf16_id(&self) -> SpecTargetBf16HeadId {
        SpecTargetBf16HeadId(self.bf16)
    }

    pub(crate) fn fp8_id(&self) -> Option<SpecTargetFp8HeadId> {
        let _ = self.fp8_kernels?;
        let (weights, scales) = self.fp8?;
        Some(SpecTargetFp8HeadId { weights, scales })
    }

    pub(crate) fn fp8_available(&self) -> bool {
        self.fp8_id().is_some()
    }

    pub(crate) fn upload_ids(&self, token_ids: &[u32]) -> Result<DeviceBuffer, String> {
        self.ctx.set_current().map_err(|e| e.to_string())?;
        let bytes = token_ids
            .len()
            .checked_mul(std::mem::size_of::<u32>())
            .ok_or("shortlist allocation overflows")?;
        let mut ids = DeviceBuffer::alloc(bytes).map_err(|e| e.to_string())?;
        let ids_bytes: Vec<_> = token_ids.iter().flat_map(|id| id.to_ne_bytes()).collect();
        ids.copy_from_host(&ids_bytes, self.stream)
            .map_err(|e| e.to_string())?;
        self.stream.synchronize().map_err(|e| e.to_string())?;
        Ok(ids)
    }

    pub(crate) fn quantize_nvfp4(
        &self,
        kernels: &Dflash2Kernels,
        n: usize,
        k: usize,
        packed: &DeviceBuffer,
        block_scales: &DeviceBuffer,
        row_scales: &DeviceBuffer,
    ) -> Result<(), String> {
        self.ctx.set_current().map_err(|e| e.to_string())?;
        kernels
            .quantize_bf16_to_nvfp4(
                self.stream,
                self.bf16,
                n as i32,
                k as i32,
                packed.as_device_ptr(),
                block_scales.as_device_ptr(),
                row_scales.as_device_ptr(),
            )
            .map_err(|e| e.to_string())?;
        self.stream.synchronize().map_err(|e| e.to_string())?;
        Ok(())
    }

    pub(crate) fn gather_shortlist_rows(
        &self,
        kernels: &Dflash2Kernels,
        ids: &DeviceBuffer,
        source: SpecTargetHeadSource<'_>,
        count: usize,
        width_bytes: usize,
    ) -> Result<DeviceBuffer, String> {
        let (size, count_i32, width_words) = shortlist_gather_geometry(count, width_bytes)?;
        let ids_bytes = count
            .checked_mul(std::mem::size_of::<u32>())
            .ok_or("shortlist allocation overflows")?;
        if ids.len_bytes() < ids_bytes {
            return Err("shortlist IDs buffer is too small".into());
        }
        self.ctx.set_current().map_err(|e| e.to_string())?;
        let source_ptr = match source {
            SpecTargetHeadSource::Bf16 => self.bf16,
            SpecTargetHeadSource::Fp8Weights => {
                if self.fp8_kernels.is_none() {
                    return Err("shortlist target head is unavailable".into());
                }
                self.fp8
                    .map(|(weights, _)| weights)
                    .ok_or("shortlist target head is unavailable")?
            }
            SpecTargetHeadSource::Fp8Scales => {
                if self.fp8_kernels.is_none() {
                    return Err("shortlist target head is unavailable".into());
                }
                self.fp8
                    .map(|(_, scales)| scales)
                    .ok_or("shortlist target head is unavailable")?
            }
            SpecTargetHeadSource::Device(buffer) => buffer.as_device_ptr(),
        };
        if source_ptr == 0 {
            return Err("shortlist target head is unavailable".into());
        }
        let output = DeviceBuffer::alloc(size).map_err(|e| e.to_string())?;
        kernels
            .gather_shortlist_rows(
                self.stream,
                output.as_device_ptr(),
                source_ptr,
                ids.as_device_ptr(),
                count_i32,
                width_words,
            )
            .map_err(|e| e.to_string())?;
        self.stream.synchronize().map_err(|e| e.to_string())?;
        Ok(output)
    }
}

/// What a speculative drafter (DFlash2) needs from its target model.
///
/// Taps are the target's hidden states at the drafter's `target_layer_ids`, exported as
/// BF16 `[row][num_tap_layers][hidden_size]`; verify / accept / commit handle up to
/// `MAX_VERIFY_B` (8) tokens per step at the engine's current position.
pub trait SpecTargetEngine: BareModelEngine {
    /// Every token id that ends generation (Qwen4: `<|im_end|>` and `<|endoftext|>`).
    fn eos_token_ids(&self) -> &[u32];
    /// Width of each hidden-state tap (and of the embedding / unembedding rows).
    fn hidden_size(&self) -> usize;
    /// Number of hidden-state taps exported per token (Inkling 4, Qwen4 5).
    fn num_tap_layers(&self) -> usize;

    /// Typed CUDA operations for the target head used by the drafter's shortlist path.
    #[doc(hidden)]
    fn target_head(&self) -> SpecTargetHead<'_>;

    fn ctx(&self) -> &CudaContext;
    fn stream(&self) -> &CudaStream;
    /// Shared BF16 kernel module (GEMMs, RMSNorm, embedding lookups, copies).
    fn common_kernels(&self) -> &InklingKernels;
    /// FP8 dense kernels when the target runs with `--fp8-dense`.
    fn fp8_kernels(&self) -> Option<&Fp8DenseKernels>;

    /// BF16 `[vocab, hidden]` token embedding.
    fn embed_ptr(&self) -> u64;
    /// `Some((rmsnorm_weight_ptr, eps))` when embeddings are RMS-normalized after the
    /// lookup (Inkling); `None` when the raw embedding row is the model input (Qwen4).
    fn embed_norm_ptr(&self) -> Option<(u64, f32)>;
    /// BF16 `[vocab, hidden]` LM head.
    fn unembed_ptr(&self) -> u64;
    /// FP8 rowwise LM head `(weights, row_scales)` when available.
    fn fp8_unembed(&self) -> Option<(u64, u64)>;

    /// Captures verify graphs for the given block sizes (1..=8) ahead of decoding.
    fn prewarm_verify_graphs(&mut self, ms: &[usize]) -> Result<(), String>;
    /// Captures fused verify + accept + commit graphs for `(nodes, is_tree)` pairs.
    fn prewarm_accept_graphs(&mut self, ms: &[(usize, bool)]) -> Result<(), String>;
    /// Batched M = 1..=8 verification at `pos()` without advancing; returns the argmax
    /// per row and the device pointer of the rows' taps.
    fn verify_block_argmax(&mut self, tokens: &[u32]) -> Result<(Vec<u32>, u64), String>;
    /// Commits the first `accepted_len` rows of the last verify block.
    fn commit_verified(&mut self, accepted_len: usize) -> Result<(), String>;
    /// Verify, greedy-accept (chain, or tree when `parents` is given) and commit in one
    /// step; stops at any of `eos_token_ids()` or after `budget` emitted tokens.
    fn verify_accept_commit(
        &mut self,
        tokens: &[u32],
        parents: Option<&[i32]>,
        budget: usize,
    ) -> Result<AcceptOutcome, String>;
    /// Prefills `tokens` after `pos()` and hands every chunk's taps to `on_chunk(engine,
    /// base_pos, taps_ptr, count)`; returns the greedy next token.
    fn prefill_with_taps(
        &mut self,
        tokens: &[u32],
        on_chunk: &mut TapSink<'_>,
    ) -> Result<u32, String>;

    /// Commits a single decode token and reports its taps to the drafter.
    fn decode_with_taps(&mut self, token: u32, on_chunk: &mut TapSink<'_>) -> Result<u32, String> {
        self.prefill_with_taps(&[token], on_chunk)
    }
}

/// Which backend a model directory needs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ModelKind {
    Inkling,
    Qwen3Moe,
    Qwen35,
    Qwen4Moe,
    MuseGlimmer,
    NemoChonk,
}

impl ModelKind {
    pub fn from_model_type(model_type: &str) -> Result<Self, String> {
        match model_type {
            "inkling2_loop" => Ok(Self::Inkling),
            "qwen3_moe" => Ok(Self::Qwen3Moe),
            "qwen3_5" => Ok(Self::Qwen35),
            "qwen4_moe" | "qwen4_moe_text" => Ok(Self::Qwen4Moe),
            "muse_glimmer" | "muse_glimmer_text" => Ok(Self::MuseGlimmer),
            "nemochonk" | "nemochonk_nano" => Ok(Self::NemoChonk),
            other => Err(format!(
                "unsupported model_type {other:?} (supported: inkling2_loop, qwen3_moe, qwen3_5, qwen4_moe, qwen4_moe_text, muse_glimmer, nemochonk)"
            )),
        }
    }

    /// Reads `model_type` (top level, else `text_config.model_type`) from `config.json`.
    /// NemoChonk checkpoints are identified from `params.json` first: they ship
    /// `hybrid_layer_pattern`, `gdp`, and `residual.wide_residual`, and may lack a
    /// usable `config.json`.
    pub fn detect(dir: &Path) -> Result<Self, String> {
        if crate::nemochonk_config::is_nemochonk_dir(dir) {
            return Ok(Self::NemoChonk);
        }
        let p = dir.join("config.json");
        let text = std::fs::read_to_string(&p).map_err(|e| format!("failed to read {}: {e}", p.display()))?;
        Self::detect_json(&text)
    }

    pub fn detect_json(text: &str) -> Result<Self, String> {
        let v: serde_json::Value = serde_json::from_str(text).map_err(|e| format!("invalid config.json: {e}"))?;
        let mt = v
            .get("model_type")
            .and_then(|m| m.as_str())
            .or_else(|| v.get("text_config").and_then(|t| t.get("model_type")).and_then(|m| m.as_str()))
            .ok_or_else(|| String::from("config.json has no model_type"))?;
        Self::from_model_type(mt)
    }
}

/// Generates up to `max_new_tokens` after `prompt` (which must extend the resident prefix
/// by at least one token when `reuse > 0`). Greedy when `sampling.is_greedy()`, otherwise
/// temperature / top-p sampling. `on_tokens` may return `false` to stop.
pub fn generate_stream(
    engine: &mut dyn BareModelEngine,
    prompt: &[u32],
    max_new_tokens: usize,
    sampling: &SamplingParams,
    on_tokens: &mut dyn FnMut(&[u32]) -> bool,
) -> Result<GenOutput, String> {
    generate_stream_after(engine, &[], prompt, max_new_tokens, sampling, on_tokens)
}

/// [`generate_stream`] when `prompt` extends `resident` tokens that are already cached:
/// `resident ++ prompt` is the context the repetition penalty sees.
pub fn generate_stream_after(
    engine: &mut dyn BareModelEngine,
    resident: &[u32],
    prompt: &[u32],
    max_new_tokens: usize,
    sampling: &SamplingParams,
    on_tokens: &mut dyn FnMut(&[u32]) -> bool,
) -> Result<GenOutput, String> {
    if prompt.is_empty() {
        return Err(String::from("prompt cannot be empty"));
    }
    let started = Instant::now();
    engine.prepare_generation(sampling.is_greedy());
    let first = engine.prefill(prompt)?;
    let history = if sampling.has_penalties() {
        sampling.history(&[resident, prompt].concat())
    } else {
        TokenHistory::default()
    };
    generate_prefilled_stream(engine, history, first, max_new_tokens, sampling, on_tokens, started)
}

/// Decode after a caller-managed prefill or a restore of the prompt's logits.
/// `first` is the greedy prediction at that boundary, ignored when sampling.
/// `history` holds the prompt context for penalties (see [`SamplingParams::history`]).
pub fn generate_prefilled_stream(
    engine: &mut dyn BareModelEngine,
    history: TokenHistory,
    first: u32,
    max_new_tokens: usize,
    sampling: &SamplingParams,
    on_tokens: &mut dyn FnMut(&[u32]) -> bool,
    started: Instant,
) -> Result<GenOutput, String> {
    generate_guided_stream(engine, history, first, max_new_tokens, sampling, None, on_tokens, started)
}

fn masked_choice(
    logits: &mut [f32],
    vocab: usize,
    guide: &mut dyn TokenGuide,
    greedy: bool,
    sampling: &SamplingParams,
    history: &TokenHistory,
    rng: &mut Rng,
) -> Result<u32, String> {
    guide.mask(logits)?;
    if !logits.iter().any(|l| l.is_finite()) {
        return Err("no finite logits satisfy the output constraints".into());
    }
    Ok(if greedy {
        argmax_f32(logits) as u32
    } else {
        sampling.sample(logits, vocab, history, rng)
    })
}

/// [`generate_prefilled_stream`] with every token accepted by `guide`. Greedy predictions it
/// allows cost nothing extra, so speculation keeps its speed.
#[allow(clippy::too_many_arguments)]
pub fn generate_guided_stream(
    engine: &mut dyn BareModelEngine,
    mut history: TokenHistory,
    first: u32,
    max_new_tokens: usize,
    sampling: &SamplingParams,
    mut guide: Option<&mut dyn TokenGuide>,
    on_tokens: &mut dyn FnMut(&[u32]) -> bool,
    started: Instant,
) -> Result<GenOutput, String> {
    let mut rng = Rng::from_seed(sampling.seed);
    let vocab = engine.vocab_size();
    // Engines without mutable host logits still pay one row copy, but not one allocation per
    // constrained token. Engines with mutable storage mask in place and avoid the copy too.
    let mut guided_logits = Vec::new();
    let mut pick = |engine: &mut dyn BareModelEngine,
                    greedy_tok: u32,
                    history: &TokenHistory,
                    guide: &mut Option<&mut dyn TokenGuide>|
     -> Result<u32, String> {
        let greedy = sampling.is_greedy();
        let Some(guide) = guide.as_mut().filter(|g| g.restricts() && !(greedy && g.allows(greedy_tok))) else {
            return Ok(if greedy {
                greedy_tok
            } else {
                engine.sync_logits()?;
                sampling.sample(engine.logits(), vocab, history, &mut rng)
            });
        };
        engine.sync_logits()?;
        if engine.logits().len() < vocab {
            return Err("logits row is shorter than the model vocabulary".into());
        }
        if let Some(logits) = engine.logits_mut() {
            let logits = logits
                .get_mut(..vocab)
                .ok_or_else(|| String::from("logits row is shorter than the model vocabulary"))?;
            return masked_choice(logits, vocab, &mut **guide, greedy, sampling, history, &mut rng);
        }
        if guided_logits.len() < vocab {
            guided_logits.resize(vocab, 0.0);
        }
        guided_logits[..vocab].copy_from_slice(&engine.logits()[..vocab]);
        masked_choice(
            &mut guided_logits[..vocab],
            vocab,
            &mut **guide,
            greedy,
            sampling,
            history,
            &mut rng,
        )
    };
    let max_new_tokens = max_new_tokens.min(engine.remaining_output_tokens());
    let mut next = pick(engine, first, &history, &mut guide)?;
    let prefill_ms = started.elapsed().as_secs_f64() * 1000.0;

    let mut generated = Vec::with_capacity(max_new_tokens.min(engine.max_seq_len()));
    let t_dec = Instant::now();
    while generated.len() < max_new_tokens {
        generated.push(next);
        history.push(next);
        let open = guide.as_mut().map_or(Ok(true), |g| g.accept(next))?;
        if !on_tokens(&[next]) || !open || engine.is_stop_token(next) || generated.len() == max_new_tokens {
            break;
        }
        if engine.pos() + 1 > engine.max_seq_len() {
            break;
        }
        let g = if sampling.is_greedy() {
            engine.greedy_step(next, max_new_tokens - generated.len())?
        } else {
            engine.decode_step(next)?
        };
        next = pick(engine, g, &history, &mut guide)?;
    }
    let decode_ms = t_dec.elapsed().as_secs_f64() * 1000.0;
    let decode_tok_s = if generated.len() > 1 && decode_ms > 0.0 {
        (generated.len() - 1) as f64 / (decode_ms / 1000.0)
    } else {
        0.0
    };
    Ok(GenOutput { token_ids: generated, prefill_ms, decode_ms, decode_tok_s })
}

impl BareModelEngine for Qwen3MoeEngine {
    fn model_type(&self) -> &'static str {
        "qwen3_moe"
    }
    fn eos_token_id(&self) -> u32 {
        self.config().eos_token_id
    }
    fn vocab_size(&self) -> usize {
        self.config().vocab_size
    }
    fn max_seq_len(&self) -> usize {
        self.max_seq_len
    }
    fn pos(&self) -> usize {
        self.pos
    }
    fn reset_caches(&mut self) -> Result<(), String> {
        Qwen3MoeEngine::reset_caches(self)
    }
    fn prefix_reuse_len(&self, prompt: &[u32]) -> usize {
        Qwen3MoeEngine::prefix_reuse_len(self, prompt)
    }
    fn prefill(&mut self, tokens: &[u32]) -> Result<u32, String> {
        Qwen3MoeEngine::prefill(self, tokens)
    }
    fn decode_step(&mut self, token: u32) -> Result<u32, String> {
        Qwen3MoeEngine::decode_step(self, token)
    }
    fn logits(&self) -> &[f32] {
        Qwen3MoeEngine::logits(self)
    }
}

impl BareModelEngine for InklingEngine {
    fn model_type(&self) -> &'static str {
        "inkling2_loop"
    }
    fn eos_token_id(&self) -> u32 {
        self.config().eos_token_id
    }
    // Deliberately the unpadded size: padding rows of the LM head must never be sampled.
    #[allow(clippy::misnamed_getters)]
    fn vocab_size(&self) -> usize {
        self.config().text_config.unpadded_vocab_size
    }
    fn max_seq_len(&self) -> usize {
        InklingEngine::max_seq_len(self)
    }
    fn pos(&self) -> usize {
        InklingEngine::pos(self)
    }
    fn reset_caches(&mut self) -> Result<(), String> {
        InklingEngine::reset_caches(self)
    }
    fn prefix_reuse_len(&self, prompt: &[u32]) -> usize {
        InklingEngine::prefix_reuse_len(self, prompt, false)
    }
    fn prefill(&mut self, tokens: &[u32]) -> Result<u32, String> {
        let tok = self.prefill_chunked(tokens, &[], |_, _, _, _| Ok(()))?;
        self.set_trait_logits_row(None);
        Ok(tok)
    }
    fn decode_step(&mut self, token: u32) -> Result<u32, String> {
        self.step_one_token(token)?;
        self.set_trait_logits_row(Some(0));
        Ok(argmax_f32(&self.logits_row_slice(0)[..self.config().text_config.unpadded_vocab_size]) as u32)
    }
    fn logits(&self) -> &[f32] {
        self.trait_logits()
    }
}

impl SpecTargetEngine for InklingEngine {
    fn eos_token_ids(&self) -> &[u32] {
        std::slice::from_ref(&self.config().eos_token_id)
    }
    fn hidden_size(&self) -> usize {
        self.config().text_config.hidden_size
    }
    fn num_tap_layers(&self) -> usize {
        crate::engine::NUM_TAP_LAYERS
    }
    fn target_head(&self) -> SpecTargetHead<'_> {
        SpecTargetHead::new(
            InklingEngine::ctx(self),
            InklingEngine::stream(self),
            InklingEngine::unembed_ptr(self),
            InklingEngine::fp8_unembed(self),
            InklingEngine::fp8_kernels(self),
        )
    }
    fn ctx(&self) -> &CudaContext {
        InklingEngine::ctx(self)
    }
    fn stream(&self) -> &CudaStream {
        InklingEngine::stream(self)
    }
    fn common_kernels(&self) -> &InklingKernels {
        self.inkling_kernels()
    }
    fn fp8_kernels(&self) -> Option<&Fp8DenseKernels> {
        InklingEngine::fp8_kernels(self)
    }
    fn embed_ptr(&self) -> u64 {
        InklingEngine::embed_ptr(self)
    }
    fn embed_norm_ptr(&self) -> Option<(u64, f32)> {
        Some((InklingEngine::embed_norm_ptr(self), self.config().text_config.rms_norm_eps))
    }
    fn unembed_ptr(&self) -> u64 {
        InklingEngine::unembed_ptr(self)
    }
    fn fp8_unembed(&self) -> Option<(u64, u64)> {
        InklingEngine::fp8_unembed(self)
    }
    fn prewarm_verify_graphs(&mut self, ms: &[usize]) -> Result<(), String> {
        InklingEngine::prewarm_verify_graphs(self, ms.iter().copied())
    }
    fn prewarm_accept_graphs(&mut self, ms: &[(usize, bool)]) -> Result<(), String> {
        InklingEngine::prewarm_accept_graphs(self, ms.iter().copied())
    }
    fn verify_block_argmax(&mut self, tokens: &[u32]) -> Result<(Vec<u32>, u64), String> {
        InklingEngine::verify_block_argmax(self, tokens)
    }
    fn commit_verified(&mut self, accepted_len: usize) -> Result<(), String> {
        InklingEngine::commit_verified(self, accepted_len)
    }
    fn verify_accept_commit(
        &mut self,
        tokens: &[u32],
        parents: Option<&[i32]>,
        budget: usize,
    ) -> Result<AcceptOutcome, String> {
        let eos = self.config().eos_token_id;
        InklingEngine::verify_accept_commit(self, tokens, parents, eos, budget)
    }
    fn prefill_with_taps(
        &mut self,
        tokens: &[u32],
        on_chunk: &mut TapSink<'_>,
    ) -> Result<u32, String> {
        self.prefill_chunked(tokens, &[], |eng, base_pos, taps, count| on_chunk(eng, base_pos, taps, count))
    }
}

#[cfg(test)]
mod tests {
    use super::{generate_guided_stream, shortlist_gather_geometry, BareModelEngine, ModelKind, TokenGuide};
    use crate::sampling::{SamplingParams, TokenHistory};
    use std::time::Instant;

    struct ShortLogits {
        logits: [f32; 3],
    }

    impl BareModelEngine for ShortLogits {
        fn model_type(&self) -> &'static str {
            "short-logits-test"
        }
        fn eos_token_id(&self) -> u32 {
            u32::MAX
        }
        fn vocab_size(&self) -> usize {
            4
        }
        fn max_seq_len(&self) -> usize {
            8
        }
        fn pos(&self) -> usize {
            0
        }
        fn reset_caches(&mut self) -> Result<(), String> {
            Ok(())
        }
        fn prefix_reuse_len(&self, _: &[u32]) -> usize {
            0
        }
        fn prefill(&mut self, _: &[u32]) -> Result<u32, String> {
            Ok(0)
        }
        fn decode_step(&mut self, _: u32) -> Result<u32, String> {
            Ok(0)
        }
        fn logits(&self) -> &[f32] {
            &self.logits
        }
    }

    struct OnlyTokenOne;

    impl TokenGuide for OnlyTokenOne {
        fn restricts(&self) -> bool {
            true
        }
        fn allows(&self, token: u32) -> bool {
            token == 1
        }
        fn mask(&mut self, logits: &mut [f32]) -> Result<(), String> {
            for (token, logit) in logits.iter_mut().enumerate() {
                if token != 1 {
                    *logit = f32::NEG_INFINITY;
                }
            }
            Ok(())
        }
        fn accept(&mut self, _: u32) -> Result<bool, String> {
            Ok(true)
        }
    }

    #[test]
    fn guided_generation_reports_short_logits_rows() {
        let mut engine = ShortLogits { logits: [0.0; 3] };
        let mut guide = OnlyTokenOne;
        let guide: &mut dyn TokenGuide = &mut guide;
        let mut on_tokens = |_: &[u32]| true;
        let result = generate_guided_stream(
            &mut engine,
            TokenHistory::default(),
            0,
            0,
            &SamplingParams::default(),
            Some(guide),
            &mut on_tokens,
            Instant::now(),
        );
        match result {
            Err(error) => assert!(error.contains("shorter than the model vocabulary"), "{error}"),
            Ok(_) => panic!("a short logits row must not be accepted"),
        }
    }


    #[test]
    fn shortlist_gather_geometry_checks_row_bytes() {
        assert!(shortlist_gather_geometry(usize::MAX, 8).is_err());
        assert!(shortlist_gather_geometry(16, 0).is_err());
        assert!(shortlist_gather_geometry(16, 3).is_err());
        let (size, count, width_words) = shortlist_gather_geometry(16, 8).unwrap();
        assert_eq!(size, 128);
        assert_eq!(count, 16);
        assert_eq!(width_words, 2);
    }

    #[test]
    fn detects_qwen4_model_types() {
        assert_eq!(ModelKind::from_model_type("qwen4_moe").unwrap(), ModelKind::Qwen4Moe);
        assert_eq!(ModelKind::from_model_type("qwen4_moe_text").unwrap(), ModelKind::Qwen4Moe);
        assert_eq!(
            ModelKind::detect_json(r#"{"model_type":"qwen4_moe"}"#).unwrap(),
            ModelKind::Qwen4Moe
        );
        assert_eq!(
            ModelKind::detect_json(
                r#"{"model_type":"qwen4_moe","text_config":{"model_type":"qwen4_moe_text"}}"#
            )
            .unwrap(),
            ModelKind::Qwen4Moe
        );
        assert!(ModelKind::detect_json(r#"{"model_type":"unknown"}"#).is_err());
    }

    #[test]
    fn detects_muse_glimmer_model_types() {
        assert_eq!(ModelKind::from_model_type("muse_glimmer").unwrap(), ModelKind::MuseGlimmer);
        assert_eq!(ModelKind::from_model_type("muse_glimmer_text").unwrap(), ModelKind::MuseGlimmer);
        assert_eq!(
            ModelKind::detect_json(r#"{"model_type":"muse_glimmer"}"#).unwrap(),
            ModelKind::MuseGlimmer
        );
        assert_eq!(
            ModelKind::detect_json(
                r#"{"model_type":"muse_glimmer","text_config":{"model_type":"muse_glimmer_text"}}"#
            )
            .unwrap(),
            ModelKind::MuseGlimmer
        );
    }

    #[test]
    fn detects_nemochonk_from_params_json() {
        let dir = std::env::temp_dir().join(format!(
            "nemochonk-kind-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(
            dir.join("params.json"),
            r#"{"hybrid_layer_pattern":"M-","gdp":{},"residual":{"wide_residual":{}}}"#,
        )
        .unwrap();
        std::fs::write(dir.join("config.json"), "Entry not found").unwrap();
        assert_eq!(ModelKind::detect(&dir).unwrap(), ModelKind::NemoChonk);
        let _ = std::fs::remove_dir_all(&dir);
        assert_eq!(
            ModelKind::from_model_type("nemochonk").unwrap(),
            ModelKind::NemoChonk
        );
    }
}
