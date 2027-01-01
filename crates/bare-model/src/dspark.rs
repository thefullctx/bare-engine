use std::fs::File;
use std::os::unix::fs::FileExt;
use std::time::Instant;

use bare_cuda::dspark_kernels::DsparkKernels;
use bare_cuda::DeviceBuffer;
use bare_runtime::arena::{UnifiedArena, DEFAULT_ARENA_ALIGN};
use bare_runtime::mem_guard::MemoryGuard;

use crate::config::MtpConfig;
use crate::engine::InklingEngine;
use crate::safetensors::{SafetensorsArchive, TensorView};
use crate::weights::DsparkWeights;

struct GpuDsparkLayer {
    dflare_norm: u64,
    input_layernorm: u64,
    post_attention_layernorm: u64,
    q_proj: u64,
    k_proj: u64,
    k_proj_ctx: u64,
    v_proj: u64,
    v_proj_ctx: u64,
    o_proj: u64,
    q_norm: u64,
    k_norm: u64,
    k_norm_ctx: u64,
    gate_proj: u64,
    up_proj: u64,
    down_proj: u64,
}

#[derive(Default)]
pub struct SpecGenOutput {
    pub token_ids: Vec<u32>,
    pub prefill_ms: f64,
    pub decode_ms: f64,
    pub decode_tok_s: f64,
    pub steps: usize,
    /// Greedy lookup proposals, when lookup was enabled for the request.
    pub lookup_steps: Option<usize>,
    /// Configured draft length: `1..=7` for a fixed K, `DRAFT_STEPS_AUTO` (0) for adaptive.
    pub draft_steps: usize,
    /// Mean K actually drafted per verify step (equals `draft_steps` when fixed).
    pub mean_draft_steps: f64,
    /// Number of adaptive K changes during decode (always 0 when fixed).
    pub k_switches: usize,
    pub mean_accept_len: f64,
    pub accept_rate_pct: f64,
    /// Accepted draft tokens over all `steps`.
    pub accepted: usize,
    pub mean_tpot_ms: f64,
    pub median_tpot_ms: f64,
    pub mean_unique_experts_per_layer: f64,
    pub draft_ms: f64,
    pub verify_ms: f64,
    pub commit_ms: f64,
}

impl SpecGenOutput {
    /// Mean accepted draft tokens per verify step, `None` when no step ran.
    pub fn accepted_per_round(&self) -> Option<f64> {
        (self.steps > 0).then(|| self.accepted as f64 / self.steps as f64)
    }
}

/// `draft_steps` sentinel selecting adaptive K (`--draft-steps auto`).
pub const DRAFT_STEPS_AUTO: usize = 0;

const ADAPT_WINDOW: usize = 8;
const ADAPT_MIN_STEPS: usize = 4;
const ADAPT_START_K: usize = 5;
const ADAPT_HIGH_K: usize = 7;
const ADAPT_LOW_K: usize = 4;
const ADAPT_UP_THRESH: f64 = 0.85;
const ADAPT_DOWN_THRESH: f64 = 0.70;
const ADAPT_FLOOR_THRESH: f64 = 0.50;

/// Chooses the draft length K for each verify step.
///
/// Fixed mode always returns the configured K. Adaptive mode tracks per-token draft
/// acceptance (accepted / examined, the same definition as `accept_rate_pct`) over the
/// last `ADAPT_WINDOW` verify steps, pure host-side integer math:
/// - rolling rate >= 85%       -> K = 7
/// - 70% <= rate < 85%         -> hold (but recover from K = 4 to K = 5)
/// - 50% <= rate < 70%         -> K = 5
/// - rate < 50%                -> K = 4
///
/// Greedy output is independent of K: every emitted token is the target model's argmax.
#[derive(Debug, Clone)]
pub struct DraftLenController {
    adaptive: bool,
    k: usize,
    hist: [(u8, u8); ADAPT_WINDOW],
    len: usize,
    head: usize,
    sum_acc: u32,
    sum_exam: u32,
    switches: usize,
}

impl DraftLenController {
    pub fn new(draft_steps: usize) -> Self {
        let adaptive = draft_steps == DRAFT_STEPS_AUTO;
        Self {
            adaptive,
            k: if adaptive { ADAPT_START_K } else { draft_steps.clamp(1, 7) },
            hist: [(0, 0); ADAPT_WINDOW],
            len: 0,
            head: 0,
            sum_acc: 0,
            sum_exam: 0,
            switches: 0,
        }
    }

    pub fn is_adaptive(&self) -> bool {
        self.adaptive
    }

    pub fn current(&self) -> usize {
        self.k
    }

    pub fn switches(&self) -> usize {
        self.switches
    }

    /// Every K this controller can ever emit (for verify-graph prewarm).
    pub fn possible_ks(&self) -> Vec<usize> {
        if self.adaptive {
            vec![ADAPT_LOW_K, ADAPT_START_K, ADAPT_HIGH_K]
        } else {
            vec![self.k]
        }
    }

    pub fn rolling_accept(&self) -> Option<f64> {
        if self.len < ADAPT_MIN_STEPS || self.sum_exam == 0 {
            return None;
        }
        Some(self.sum_acc as f64 / self.sum_exam as f64)
    }

    /// Records one verify step: `accepted` draft tokens matched out of `examined` compared.
    pub fn observe(&mut self, accepted: usize, examined: usize) {
        if !self.adaptive || examined == 0 {
            return;
        }
        let entry = (accepted.min(255) as u8, examined.min(255) as u8);
        if self.len == ADAPT_WINDOW {
            let (a, e) = self.hist[self.head];
            self.sum_acc -= a as u32;
            self.sum_exam -= e as u32;
        } else {
            self.len += 1;
        }
        self.hist[self.head] = entry;
        self.head = (self.head + 1) % ADAPT_WINDOW;
        self.sum_acc += entry.0 as u32;
        self.sum_exam += entry.1 as u32;

        let Some(rate) = self.rolling_accept() else {
            return;
        };
        let next = if rate >= ADAPT_UP_THRESH {
            ADAPT_HIGH_K
        } else if rate >= ADAPT_DOWN_THRESH {
            self.k.max(ADAPT_START_K)
        } else if rate >= ADAPT_FLOOR_THRESH {
            ADAPT_START_K
        } else {
            ADAPT_LOW_K
        };
        if next != self.k {
            self.k = next;
            self.switches += 1;
        }
    }
}

/// DSpark context KV of a stored prefix-cache conversation (layout of the live caches).
pub struct DsparkSnapshot {
    _arena: UnifiedArena,
    k_ctx_caches: Vec<u64>,
    v_ctx_caches: Vec<u64>,
}

pub struct DsparkEngine {
    pub(crate) tap: crate::xray::Tap,
    cfg: MtpConfig,
    vocab_size: usize,
    unpadded_vocab_size: usize,
    dk: DsparkKernels,
    _arena: UnifiedArena,
    _alpha_buf: DeviceBuffer,
    anchor_tok_buf: DeviceBuffer,
    draft_toks_buf: DeviceBuffer,

    // Weights on GPU
    mask_embed: u64,
    norm: u64,
    layers: Vec<GpuDsparkLayer>,
    markov_dflare_norm: u64,
    rnn_proj_w: u64,
    rnn_proj_b: u64,
    markov_w1: u64,
    fold_w: u64,
    fold_b: u64,
    fuse_alphas: Vec<u64>, // 4 pointers of [4] F32 (layers 0..2 + markov_head)

    // Context KV caches [3][max_seq_len, kv_dim] BF16
    k_ctx_caches: Vec<u64>,
    v_ctx_caches: Vec<u64>,
    f_rnn: u64,
    rnn_state_a: u64,
    rnn_state_b: u64,
    rnn_latent: u64,
    rnn_concat_bf16: u64,
    rnn_proj_out_bf16: u64,

    // Scratch buffers for block_size=8
    ctx_mixed: u64,
    ctx_k: u64,
    ctx_v: u64,
    blk_hidden: u64,
    blk_residual: u64,
    blk_normed: u64,
    blk_q: u64,
    blk_k: u64,
    blk_v: u64,
    blk_attn_out: u64,
    blk_attn_part_out: u64,
    blk_attn_part_m: u64,
    blk_attn_part_l: u64,
    blk_o: u64,
    blk_gate: u64,
    blk_up: u64,
    blk_mlp: u64,
    base_logits_f32: u64,
    step_logits_f32: u64,
}

fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

fn read_exact_at(file: &File, mut dst: &mut [u8], mut offset: u64) -> Result<(), String> {
    while !dst.is_empty() {
        let n = file
            .read_at(dst, offset)
            .map_err(|e| format!("dspark pread failed at {offset}: {e}"))?;
        if n == 0 {
            return Err(String::from("unexpected EOF in dspark pread"));
        }
        dst = &mut dst[n..];
        offset += n as u64;
    }
    Ok(())
}

impl DsparkEngine {
    pub fn load(
        archive: &SafetensorsArchive,
        weights: &DsparkWeights<'_>,
        engine: &InklingEngine,
        guard: &MemoryGuard,
        max_seq_len: usize,
    ) -> Result<Self, String> {
        engine.ctx().set_current().map_err(|e| e.to_string())?;
        let tc = &engine.config().text_config;
        let cfg = engine.config().mtp_config.clone();
        let dk = DsparkKernels::load().map_err(|e| e.to_string())?;

        let h = cfg.hidden_size;
        let q_dim = cfg.num_attention_heads * cfg.head_dim;
        let kv_dim = cfg.num_key_value_heads * cfg.head_dim;
        let inter = cfg.intermediate_size;
        let vocab = tc.vocab_size;
        let mr = cfg.markov_rank;
        let blk = cfg.block_size;

        let fold_w_bytes = vocab * mr * 2;
        let fold_b_bytes = vocab * 4;
        let kv_bytes = cfg.num_hidden_layers * 2 * max_seq_len * kv_dim * 2;
        let logits_bytes = blk * vocab * 4;
        let scratch_bytes = 32 * 1024 * 1024;
        let arena_bytes = weights.total_bytes
            + fold_w_bytes
            + fold_b_bytes
            + kv_bytes
            + logits_bytes
            + scratch_bytes
            + weights.tensor_count * DEFAULT_ARENA_ALIGN;

        let mut arena =
            UnifiedArena::allocate_device(arena_bytes, guard).map_err(|e| e.to_string())?;
        let file = File::open(archive.file_path())
            .map_err(|e| format!("failed to open {}: {e}", archive.file_path().display()))?;
        let mut stage: Vec<u8> = Vec::with_capacity(4 * 1024 * 1024);

        let mut load_view = |view: TensorView<'_>| -> Result<u64, String> {
            let s = arena
                .alloc_aligned(view.data.len(), DEFAULT_ARENA_ALIGN)
                .map_err(|e| e.to_string())?;
            let off = archive.tensor_file_offset(&view);
            stage.resize(view.data.len(), 0);
            read_exact_at(&file, &mut stage, off)?;
            bare_cuda::copy_to_device_sync(s.device_ptr, &stage).map_err(|e| e.to_string())?;
            Ok(s.device_ptr)
        };

        let mask_embed = load_view(weights.mask_embed)?;
        let norm = load_view(weights.norm)?;
        let mut layers = Vec::with_capacity(weights.layers.len());
        for l in &weights.layers {
            layers.push(GpuDsparkLayer {
                dflare_norm: load_view(l.dflare_norm)?,
                input_layernorm: load_view(l.input_layernorm)?,
                post_attention_layernorm: load_view(l.post_attention_layernorm)?,
                q_proj: load_view(l.q_proj)?,
                k_proj: load_view(l.k_proj)?,
                k_proj_ctx: load_view(l.k_proj_ctx)?,
                v_proj: load_view(l.v_proj)?,
                v_proj_ctx: load_view(l.v_proj_ctx)?,
                o_proj: load_view(l.o_proj)?,
                q_norm: load_view(l.q_norm)?,
                k_norm: load_view(l.k_norm)?,
                k_norm_ctx: load_view(l.k_norm_ctx)?,
                gate_proj: load_view(l.gate_proj)?,
                up_proj: load_view(l.up_proj)?,
                down_proj: load_view(l.down_proj)?,
            });
        }
        let markov_dflare_norm = load_view(weights.markov_head.dflare_norm)?;
        let rnn_proj_w = load_view(weights.markov_head.rnn_proj_weight)?;
        let rnn_proj_b = load_view(weights.markov_head.rnn_proj_bias)?;
        let hidden_out_w = load_view(weights.markov_head.hidden_out_weight)?;
        let hidden_out_b = load_view(weights.markov_head.hidden_out_bias)?;
        let markov_w1 = load_view(weights.markov_head.markov_w1)?;

        // Softmax fuse_weight [4, 4] BF16 -> F32
        let fw_u16 = unsafe {
            std::slice::from_raw_parts(
                weights.fuse_weight.data.as_ptr() as *const u16,
                weights.fuse_weight.numel(),
            )
        };
        let mut alpha_buf =
            DeviceBuffer::alloc_managed(16 * std::mem::size_of::<f32>()).map_err(|e| e.to_string())?;
        let alpha_dst = unsafe { alpha_buf.as_host_slice_mut::<f32>() };
        for row in 0..4 {
            let mut mx = f32::NEG_INFINITY;
            for c in 0..4 {
                mx = mx.max(bf16_to_f32(fw_u16[row * 4 + c]));
            }
            let mut sum = 0.0f32;
            for c in 0..4 {
                let e = (bf16_to_f32(fw_u16[row * 4 + c]) - mx).exp();
                alpha_dst[row * 4 + c] = e;
                sum += e;
            }
            for c in 0..4 {
                alpha_dst[row * 4 + c] /= sum;
            }
        }
        let fuse_alphas = (0..4)
            .map(|r| alpha_buf.as_device_ptr() + (r * 4 * 4) as u64)
            .collect();

        let mut alloc = |bytes: usize| -> Result<u64, String> {
            let s = arena
                .alloc_aligned(bytes.max(16), DEFAULT_ARENA_ALIGN)
                .map_err(|e| e.to_string())?;
            Ok(s.device_ptr)
        };

        let fold_w = alloc(fold_w_bytes)?;
        let fold_b = alloc(fold_b_bytes)?;

        // Precompute fold_w = unembed @ hidden_out_w, fold_b = unembed @ hidden_out_b
        dk.fold_precompute(
            engine.stream(),
            engine.unembed_ptr(),
            hidden_out_w,
            vocab as i32,
            h as i32,
            mr as i32,
            fold_w,
        )
        .map_err(|e| e.to_string())?;
        engine
            .inkling_kernels()
            .linear_f32(
                engine.stream(),
                hidden_out_b,
                engine.unembed_ptr(),
                h as i32,
                vocab as i32,
                fold_b,
            )
            .map_err(|e| e.to_string())?;
        engine.stream().synchronize().map_err(|e| e.to_string())?;

        let mut k_ctx_caches = Vec::with_capacity(cfg.num_hidden_layers);
        let mut v_ctx_caches = Vec::with_capacity(cfg.num_hidden_layers);
        for _ in 0..cfg.num_hidden_layers {
            k_ctx_caches.push(alloc(max_seq_len * kv_dim * 2)?);
            v_ctx_caches.push(alloc(max_seq_len * kv_dim * 2)?);
        }

        let f_rnn = alloc(h * 2)?;
        let rnn_state_a = alloc(mr * 2)?;
        let rnn_state_b = alloc(mr * 2)?;
        let rnn_latent = alloc(mr * 2)?;
        let rnn_concat_bf16 = alloc((2 * mr + 2 * h) * 2)?;
        let rnn_proj_out_bf16 = alloc(3 * mr * 2)?;
        // Context projection scratch covers a whole batched-prefill chunk.
        let ctx_rows = blk.max(engine.prefill_capacity());
        let ctx_mixed = alloc(ctx_rows * h * 2)?;
        let ctx_k = alloc(ctx_rows * kv_dim * 2)?;
        let ctx_v = alloc(ctx_rows * kv_dim * 2)?;
        let blk_hidden = alloc(blk * h * 2)?;
        let blk_residual = alloc(blk * h * 2)?;
        let blk_normed = alloc(blk * h * 2)?;
        let blk_q = alloc(blk * q_dim * 2)?;
        let blk_k = alloc(blk * kv_dim * 2)?;
        let blk_v = alloc(blk * kv_dim * 2)?;
        let blk_attn_out = alloc(blk * q_dim * 2)?;
        let blk_attn_part_out = alloc(blk * cfg.num_attention_heads * 8 * cfg.head_dim * 4)?;
        let blk_attn_part_m = alloc(blk * cfg.num_attention_heads * 8 * 4)?;
        let blk_attn_part_l = alloc(blk * cfg.num_attention_heads * 8 * 4)?;
        let blk_o = alloc(blk * h * 2)?;
        let blk_gate = alloc(blk * inter * 2)?;
        let blk_up = alloc(blk * inter * 2)?;
        let blk_mlp = alloc(blk * h * 2)?;
        let base_logits_f32 = alloc(blk * vocab * 4)?;
        let step_logits_f32 = alloc(vocab * 4)?;

        let anchor_tok_buf = DeviceBuffer::alloc_managed(4).map_err(|e| e.to_string())?;
        let draft_toks_buf = DeviceBuffer::alloc_managed(blk * 4).map_err(|e| e.to_string())?;

        Ok(Self {
            tap: Default::default(),
            cfg,
            vocab_size: vocab,
            unpadded_vocab_size: tc.unpadded_vocab_size,
            dk,
            _arena: arena,
            _alpha_buf: alpha_buf,
            anchor_tok_buf,
            draft_toks_buf,
            mask_embed,
            norm,
            layers,
            markov_dflare_norm,
            rnn_proj_w,
            rnn_proj_b,
            markov_w1,
            fold_w,
            fold_b,
            fuse_alphas,
            k_ctx_caches,
            v_ctx_caches,
            f_rnn,
            rnn_state_a,
            rnn_state_b,
            rnn_latent,
            rnn_concat_bf16,
            rnn_proj_out_bf16,
            ctx_mixed,
            ctx_k,
            ctx_v,
            blk_hidden,
            blk_residual,
            blk_normed,
            blk_q,
            blk_k,
            blk_v,
            blk_attn_out,
            blk_attn_part_out,
            blk_attn_part_m,
            blk_attn_part_l,
            blk_o,
            blk_gate,
            blk_up,
            blk_mlp,
            base_logits_f32,
            step_logits_f32,
        })
    }

    fn ctx_row_bytes(&self) -> usize {
        self.cfg.num_key_value_heads * self.cfg.head_dim * 2
    }

    /// Device bytes one context-KV snapshot needs.
    pub fn ctx_snapshot_bytes(&self, engine: &InklingEngine) -> usize {
        2 * self.k_ctx_caches.len() * (engine.max_seq_len() * self.ctx_row_bytes() + DEFAULT_ARENA_ALIGN)
    }

    /// Allocates an empty context-KV snapshot for the prefix cache.
    pub fn alloc_ctx_snapshot(&self, engine: &InklingEngine, guard: &MemoryGuard) -> Result<DsparkSnapshot, String> {
        let layer_bytes = engine.max_seq_len() * self.ctx_row_bytes();
        let n = self.k_ctx_caches.len();
        let mut arena = UnifiedArena::allocate_device(self.ctx_snapshot_bytes(engine), guard)
            .map_err(|e| e.to_string())?;
        let mut alloc = |bytes: usize| -> Result<u64, String> {
            arena
                .alloc_aligned(bytes.max(16), DEFAULT_ARENA_ALIGN)
                .map(|s| s.device_ptr)
                .map_err(|e| e.to_string())
        };
        let mut k = Vec::with_capacity(n);
        let mut v = Vec::with_capacity(n);
        for _ in 0..n {
            k.push(alloc(layer_bytes)?);
            v.push(alloc(layer_bytes)?);
        }
        Ok(DsparkSnapshot { _arena: arena, k_ctx_caches: k, v_ctx_caches: v })
    }

    /// Exchanges the first `rows` context-KV positions with `snap`. The f_rnn context is
    /// rebuilt by the `commit_context` of the next prefill, which always has >= 1 token.
    pub fn swap_ctx(&self, engine: &InklingEngine, snap: &mut DsparkSnapshot, rows: usize) -> Result<(), String> {
        let ik = engine.inkling_kernels();
        let stream = engine.stream();
        let bytes = rows.min(engine.max_seq_len()) * self.ctx_row_bytes();
        for i in 0..self.k_ctx_caches.len() {
            ik.swap_bytes(stream, self.k_ctx_caches[i], snap.k_ctx_caches[i], bytes)
                .map_err(|e| e.to_string())?;
            ik.swap_bytes(stream, self.v_ctx_caches[i], snap.v_ctx_caches[i], bytes)
                .map_err(|e| e.to_string())?;
        }
        stream.synchronize().map_err(|e| e.to_string())
    }

    pub(crate) fn ssd_ctx_geom(&self) -> String {
        format!("dspark layers={} row={}", self.k_ctx_caches.len(), self.ctx_row_bytes())
    }

    pub(crate) fn ssd_ctx_regions(&self, max_seq_len: usize, pos: usize) -> Vec<(u64, usize)> {
        let bytes = pos.min(max_seq_len) * self.ctx_row_bytes();
        let mut r = Vec::with_capacity(2 * self.k_ctx_caches.len());
        for i in 0..self.k_ctx_caches.len() {
            r.push((self.k_ctx_caches[i], bytes));
            r.push((self.v_ctx_caches[i], bytes));
        }
        r
    }

    pub fn commit_context(
        &mut self,
        engine: &InklingEngine,
        taps_bf16: u64,
        start_pos: usize,
        count: usize,
    ) -> Result<(), String> {
        let stream = engine.stream();
        let ik = engine.inkling_kernels();
        let h = self.cfg.hidden_size as i32;
        let kv_dim = (self.cfg.num_key_value_heads * self.cfg.head_dim) as i32;
        let eps = self.cfg.rms_norm_eps;
        let m = count as i32;
        let m_u32 = count as u32;

        for (i, l) in self.layers.iter().enumerate() {
            self.dk
                .mix_rmsnorm(stream, m_u32, taps_bf16, self.fuse_alphas[i], l.dflare_norm, h, eps, self.ctx_mixed)
                .map_err(|e| e.to_string())?;
            ik.linear_bf16_batched(stream, self.ctx_mixed, l.k_proj_ctx, m, h, kv_dim, self.ctx_k)
                .map_err(|e| e.to_string())?;
            ik.linear_bf16_batched(stream, self.ctx_mixed, l.v_proj_ctx, m, h, kv_dim, self.ctx_v)
                .map_err(|e| e.to_string())?;
            ik.rms_norm_bf16(
                stream,
                m_u32 * self.cfg.num_key_value_heads as u32,
                self.ctx_k,
                l.k_norm_ctx,
                self.cfg.head_dim as i32,
                eps,
                self.ctx_k,
            )
            .map_err(|e| e.to_string())?;
            self.dk
                .rope_neox(
                    stream,
                    self.ctx_k,
                    start_pos as i32,
                    m,
                    self.cfg.num_key_value_heads as i32,
                    self.cfg.head_dim as i32,
                    self.cfg.rope_theta,
                )
                .map_err(|e| e.to_string())?;
            unsafe {
                self.anchor_tok_buf.as_host_slice_mut::<i32>()[0] = start_pos as i32;
            }
            ik.kv_cache_write_batch(
                stream,
                self.ctx_k,
                self.ctx_v,
                self.k_ctx_caches[i],
                self.v_ctx_caches[i],
                self.anchor_tok_buf.as_device_ptr(),
                m,
                kv_dim,
                engine.max_seq_len() as i32,
            )
            .map_err(|e| e.to_string())?;
        }

        // Update f_rnn from the last accepted token's taps
        let last_tap = taps_bf16 + ((count - 1) * 4 * self.cfg.hidden_size * 2) as u64;
        self.dk
            .mix_rmsnorm(
                stream,
                1,
                last_tap,
                self.fuse_alphas[3],
                self.markov_dflare_norm,
                h,
                eps,
                self.f_rnn,
            )
            .map_err(|e| e.to_string())?;

        stream.synchronize().map_err(|e| e.to_string())
    }

    pub fn draft_block(
        &mut self,
        engine: &InklingEngine,
        anchor_tok: u32,
        start_pos: usize,
        draft_steps: usize,
    ) -> Result<Vec<u32>, String> {
        let stream = engine.stream();
        let ik = engine.inkling_kernels();
        let k_steps = draft_steps.clamp(1, self.cfg.block_size - 1);
        let blk = k_steps + 1;
        let h = self.cfg.hidden_size as i32;
        let hidden_1_to_7 = self.run_draft_block_backbone(engine, anchor_tok, start_pos, blk)?;

        let draft_ptr = self.draft_toks_buf.as_device_ptr();
        let mut cur_state = self.rnn_state_a;
        let mut next_state = self.rnn_state_b;

        for step in 0..(blk - 1) {
            let step_hidden = hidden_1_to_7 + (step * self.cfg.hidden_size * 2) as u64;
            let step_base_logits = self.base_logits_f32 + (step * self.vocab_size * 4) as u64;
            let prev_tok_ptr = draft_ptr + (step * 4) as u64;
            let next_tok_ptr = draft_ptr + ((step + 1) * 4) as u64;
            let mr = self.cfg.markov_rank as i32;
            self.dk
                .rnn_concat(
                    stream,
                    cur_state,
                    prev_tok_ptr,
                    self.markov_w1,
                    step_hidden,
                    self.f_rnn,
                    mr,
                    h,
                    self.rnn_concat_bf16,
                )
                .map_err(|e| e.to_string())?;
            ik.linear_bf16(
                stream,
                self.rnn_concat_bf16,
                self.rnn_proj_w,
                2 * mr + 2 * h,
                3 * mr,
                self.rnn_proj_out_bf16,
            )
            .map_err(|e| e.to_string())?;
            self.dk
                .rnn_gates(
                    stream,
                    self.rnn_proj_out_bf16,
                    self.rnn_proj_b,
                    cur_state,
                    mr,
                    next_state,
                    self.rnn_latent,
                )
                .map_err(|e| e.to_string())?;
            self.dk
                .step_logits(
                    stream,
                    step_base_logits,
                    self.rnn_latent,
                    self.fold_w,
                    self.fold_b,
                    self.vocab_size as i32,
                    self.unpadded_vocab_size as i32,
                    mr,
                    self.step_logits_f32,
                )
                .map_err(|e| e.to_string())?;
            ik.argmax_rows_f32(
                stream,
                1,
                self.step_logits_f32,
                self.vocab_size as i32,
                next_tok_ptr,
            )
            .map_err(|e| e.to_string())?;
            std::mem::swap(&mut cur_state, &mut next_state);
        }

        stream.synchronize().map_err(|e| e.to_string())?;
        let mut out = Vec::with_capacity(blk);
        unsafe {
            let s = self.draft_toks_buf.as_host_slice::<i32>();
            out.extend(s[..blk].iter().map(|&t| t as u32));
        }
        Ok(out)
    }

    pub fn draft_block_sampled(
        &mut self,
        engine: &InklingEngine,
        anchor_tok: u32,
        start_pos: usize,
        draft_steps: usize,
        sampling: &crate::sampling::SamplingParams,
        rng: &mut crate::sampling::Rng,
    ) -> Result<(Vec<u32>, Vec<Vec<f32>>), String> {
        let stream = engine.stream();
        let ik = engine.inkling_kernels();
        let k_steps = draft_steps.clamp(1, self.cfg.block_size - 1);
        let blk = k_steps + 1;
        let h = self.cfg.hidden_size as i32;
        let hidden_1_to_7 = self.run_draft_block_backbone(engine, anchor_tok, start_pos, blk)?;

        let draft_ptr = self.draft_toks_buf.as_device_ptr();
        let mut cur_state = self.rnn_state_a;
        let mut next_state = self.rnn_state_b;
        let mut host_logits = vec![0.0f32; self.vocab_size];
        let mut q_probs = Vec::with_capacity(k_steps);

        for step in 0..(blk - 1) {
            let step_hidden = hidden_1_to_7 + (step * self.cfg.hidden_size * 2) as u64;
            let step_base_logits = self.base_logits_f32 + (step * self.vocab_size * 4) as u64;
            let prev_tok_ptr = draft_ptr + (step * 4) as u64;
            let mr = self.cfg.markov_rank as i32;
            self.dk
                .rnn_concat(
                    stream,
                    cur_state,
                    prev_tok_ptr,
                    self.markov_w1,
                    step_hidden,
                    self.f_rnn,
                    mr,
                    h,
                    self.rnn_concat_bf16,
                )
                .map_err(|e| e.to_string())?;
            ik.linear_bf16(
                stream,
                self.rnn_concat_bf16,
                self.rnn_proj_w,
                2 * mr + 2 * h,
                3 * mr,
                self.rnn_proj_out_bf16,
            )
            .map_err(|e| e.to_string())?;
            self.dk
                .rnn_gates(
                    stream,
                    self.rnn_proj_out_bf16,
                    self.rnn_proj_b,
                    cur_state,
                    mr,
                    next_state,
                    self.rnn_latent,
                )
                .map_err(|e| e.to_string())?;
            self.dk
                .step_logits(
                    stream,
                    step_base_logits,
                    self.rnn_latent,
                    self.fold_w,
                    self.fold_b,
                    self.vocab_size as i32,
                    self.unpadded_vocab_size as i32,
                    mr,
                    self.step_logits_f32,
                )
                .map_err(|e| e.to_string())?;
            stream.synchronize().map_err(|e| e.to_string())?;
            let host_bytes = unsafe {
                std::slice::from_raw_parts_mut(
                    host_logits.as_mut_ptr() as *mut u8,
                    self.vocab_size * 4,
                )
            };
            bare_cuda::copy_from_device_sync(host_bytes, self.step_logits_f32)
                .map_err(|e| e.to_string())?;
            let draft_sampling = sampling.draft_proposal_params();
            let q = crate::sampling::logits_to_probs(
                &host_logits,
                self.unpadded_vocab_size,
                draft_sampling.temperature,
                draft_sampling.top_p,
            );
            let next_tok = crate::sampling::sample_from_probs(&q, rng);
            unsafe {
                self.draft_toks_buf.as_host_slice_mut::<i32>()[step + 1] = next_tok as i32;
            }
            q_probs.push(q);
            std::mem::swap(&mut cur_state, &mut next_state);
        }

        let mut out = Vec::with_capacity(blk);
        unsafe {
            let s = self.draft_toks_buf.as_host_slice::<i32>();
            out.extend(s[..blk].iter().map(|&t| t as u32));
        }
        Ok((out, q_probs))
    }

    fn run_draft_block_backbone(
        &mut self,
        engine: &InklingEngine,
        anchor_tok: u32,
        start_pos: usize,
        blk: usize,
    ) -> Result<u64, String> {
        let stream = engine.stream();
        let ik = engine.inkling_kernels();
        let m = blk as i32;
        let m_u32 = blk as u32;
        let h = self.cfg.hidden_size as i32;
        let q_dim = (self.cfg.num_attention_heads * self.cfg.head_dim) as i32;
        let kv_dim = (self.cfg.num_key_value_heads * self.cfg.head_dim) as i32;
        let inter = self.cfg.intermediate_size as i32;
        let eps = self.cfg.rms_norm_eps;
        let attn_scale = (self.cfg.head_dim as f32).powf(-0.5);

        unsafe {
            self.anchor_tok_buf.as_host_slice_mut::<i32>()[0] = anchor_tok as i32;
        }
        ik.embed_lookup(
            stream,
            engine.embed_ptr(),
            engine.embed_norm_ptr(),
            self.anchor_tok_buf.as_device_ptr(),
            h,
            eps,
            self.blk_hidden,
        )
        .map_err(|e| e.to_string())?;
        for b in 1..blk {
            ik.copy_bf16(
                stream,
                self.mask_embed,
                self.blk_hidden + (b * self.cfg.hidden_size * 2) as u64,
                h,
            )
            .map_err(|e| e.to_string())?;
        }

        // 3 DFlash layers
        let mut first = true;
        for (i, l) in self.layers.iter().enumerate() {
            if first {
                ik.copy_bf16(stream, self.blk_hidden, self.blk_residual, m * h)
                    .map_err(|e| e.to_string())?;
                ik.rms_norm_bf16(stream, m_u32, self.blk_hidden, l.input_layernorm, h, eps, self.blk_normed)
                    .map_err(|e| e.to_string())?;
                first = false;
            } else {
                ik.residual_add2(stream, self.blk_residual, self.blk_mlp, m * h, self.blk_residual)
                    .map_err(|e| e.to_string())?;
                ik.rms_norm_bf16(stream, m_u32, self.blk_residual, l.input_layernorm, h, eps, self.blk_normed)
                    .map_err(|e| e.to_string())?;
            }

            ik.linear_bf16_batched(stream, self.blk_normed, l.q_proj, m, h, q_dim, self.blk_q)
                .map_err(|e| e.to_string())?;
            ik.linear_bf16_batched(stream, self.blk_normed, l.k_proj, m, h, kv_dim, self.blk_k)
                .map_err(|e| e.to_string())?;
            ik.linear_bf16_batched(stream, self.blk_normed, l.v_proj, m, h, kv_dim, self.blk_v)
                .map_err(|e| e.to_string())?;

            ik.rms_norm_bf16(
                stream,
                m_u32 * self.cfg.num_attention_heads as u32,
                self.blk_q,
                l.q_norm,
                self.cfg.head_dim as i32,
                eps,
                self.blk_q,
            )
            .map_err(|e| e.to_string())?;
            ik.rms_norm_bf16(
                stream,
                m_u32 * self.cfg.num_key_value_heads as u32,
                self.blk_k,
                l.k_norm,
                self.cfg.head_dim as i32,
                eps,
                self.blk_k,
            )
            .map_err(|e| e.to_string())?;

            self.dk
                .rope_neox(
                    stream,
                    self.blk_q,
                    start_pos as i32,
                    m,
                    self.cfg.num_attention_heads as i32,
                    self.cfg.head_dim as i32,
                    self.cfg.rope_theta,
                )
                .map_err(|e| e.to_string())?;
            self.dk
                .rope_neox(
                    stream,
                    self.blk_k,
                    start_pos as i32,
                    m,
                    self.cfg.num_key_value_heads as i32,
                    self.cfg.head_dim as i32,
                    self.cfg.rope_theta,
                )
                .map_err(|e| e.to_string())?;

            let win = if self.cfg.local_layer_ids.contains(&i) {
                self.cfg.sliding_window_size as i32
            } else {
                -1
            };
            if self.cfg.head_dim == 128
                && self.cfg.num_attention_heads.is_multiple_of(self.cfg.num_key_value_heads)
                && m <= 8
            {
                const NUM_SPLITS: i32 = 8;
                self.dk
                    .dspark_attn_flash_splitk(
                        stream,
                        self.blk_q,
                        self.k_ctx_caches[i],
                        self.v_ctx_caches[i],
                        self.blk_k,
                        self.blk_v,
                        start_pos as i32,
                        m,
                        self.cfg.num_attention_heads as i32,
                        self.cfg.num_key_value_heads as i32,
                        win,
                        NUM_SPLITS,
                        attn_scale,
                        self.blk_attn_part_out,
                        self.blk_attn_part_m,
                        self.blk_attn_part_l,
                    )
                    .map_err(|e| e.to_string())?;
                self.dk
                    .dspark_attn_splitk_reduce(
                        stream,
                        self.blk_attn_part_out,
                        self.blk_attn_part_m,
                        self.blk_attn_part_l,
                        self.cfg.num_attention_heads as i32,
                        m,
                        NUM_SPLITS,
                        self.blk_attn_out,
                    )
                    .map_err(|e| e.to_string())?;
            } else {
                self.dk
                    .dspark_attn(
                        stream,
                        self.blk_q,
                        self.k_ctx_caches[i],
                        self.v_ctx_caches[i],
                        self.blk_k,
                        self.blk_v,
                        start_pos as i32,
                        m,
                        self.cfg.num_attention_heads as i32,
                        self.cfg.num_key_value_heads as i32,
                        self.cfg.head_dim as i32,
                        win,
                        attn_scale,
                        self.blk_attn_out,
                    )
                    .map_err(|e| e.to_string())?;
            }

            ik.linear_bf16_batched(stream, self.blk_attn_out, l.o_proj, m, q_dim, h, self.blk_o)
                .map_err(|e| e.to_string())?;
            ik.residual_add2(stream, self.blk_residual, self.blk_o, m * h, self.blk_residual)
                .map_err(|e| e.to_string())?;
            ik.rms_norm_bf16(
                stream,
                m_u32,
                self.blk_residual,
                l.post_attention_layernorm,
                h,
                eps,
                self.blk_normed,
            )
            .map_err(|e| e.to_string())?;

            ik.linear_bf16_batched(stream, self.blk_normed, l.gate_proj, m, h, inter, self.blk_gate)
                .map_err(|e| e.to_string())?;
            ik.linear_bf16_batched(stream, self.blk_normed, l.up_proj, m, h, inter, self.blk_up)
                .map_err(|e| e.to_string())?;
            self.dk
                .swiglu(stream, self.blk_gate, self.blk_up, m * inter, self.blk_gate)
                .map_err(|e| e.to_string())?;
            ik.linear_bf16_batched(stream, self.blk_gate, l.down_proj, m, inter, h, self.blk_mlp)
                .map_err(|e| e.to_string())?;
        }

        ik.residual_add2(stream, self.blk_residual, self.blk_mlp, m * h, self.blk_residual)
            .map_err(|e| e.to_string())?;
        ik.rms_norm_bf16(stream, m_u32, self.blk_residual, self.norm, h, eps, self.blk_hidden)
            .map_err(|e| e.to_string())?;

        // Batched M=7 base logits on positions 1..8
        let hidden_1_to_7 = self.blk_hidden + (self.cfg.hidden_size * 2) as u64;
        if let (Some((w_fp8, s_fp8)), Some(fp8k)) = (engine.fp8_unembed(), engine.fp8_kernels()) {
            fp8k.linear_fp8_batched_f32(
                stream,
                hidden_1_to_7,
                w_fp8,
                s_fp8,
                (blk - 1) as i32,
                h,
                self.vocab_size as i32,
                self.base_logits_f32,
            )
            .map_err(|e| e.to_string())?;
        } else {
            ik.linear_f32_batched(
                stream,
                hidden_1_to_7,
                engine.unembed_ptr(),
                (blk - 1) as i32,
                h,
                self.vocab_size as i32,
                self.base_logits_f32,
            )
            .map_err(|e| e.to_string())?;
        }

        // Autoregressive Markov RNN for 7 draft steps (fully async on GPU, 1 sync at end)
        unsafe {
            let _ = bare_cuda::ffi::cuMemsetD8Async(
                self.rnn_state_a,
                0,
                self.cfg.markov_rank * 2,
                stream.raw(),
            );
            self.draft_toks_buf.as_host_slice_mut::<i32>()[0] = anchor_tok as i32;
        }
        Ok(hidden_1_to_7)
    }
}

pub fn generate_speculative_greedy(
    engine: &mut InklingEngine,
    dspark: &mut crate::dflash2::SpecDrafter,
    prompt_ids: &[u32],
    max_new_tokens: usize,
) -> Result<SpecGenOutput, String> {
    generate_speculative_multimodal_stream(
        engine,
        dspark,
        prompt_ids,
        &[],
        max_new_tokens,
        7,
        &mut |_| true,
    )
}

pub fn generate_speculative_stream(
    engine: &mut InklingEngine,
    dspark: &mut crate::dflash2::SpecDrafter,
    prompt_ids: &[u32],
    max_new_tokens: usize,
    on_tokens: &mut dyn FnMut(&[u32]) -> bool,
) -> Result<SpecGenOutput, String> {
    generate_speculative_multimodal_stream(
        engine,
        dspark,
        prompt_ids,
        &[],
        max_new_tokens,
        7,
        on_tokens,
    )
}

pub fn generate_speculative_multimodal_stream(
    engine: &mut InklingEngine,
    dspark: &mut crate::dflash2::SpecDrafter,
    prompt_ids: &[u32],
    visual_spans: &[(usize, u64, usize)],
    max_new_tokens: usize,
    draft_steps: usize,
    on_tokens: &mut dyn FnMut(&[u32]) -> bool,
) -> Result<SpecGenOutput, String> {
    generate_speculative_with_lookup_history(
        engine, dspark, prompt_ids, prompt_ids, visual_spans, max_new_tokens, draft_steps, on_tokens,
    )
}

/// Pre-captures all verify/accept, token-tree, and drafter CUDA graphs at startup so the
/// first live `bare serve` / `bare chat` turn does not pay lazy graph-capture latency.
pub fn prewarm_speculative_graphs(
    engine: &mut InklingEngine,
    dspark: &mut crate::dflash2::SpecDrafter,
    draft_steps: usize,
) -> Result<(), String> {
    let kctl = DraftLenController::new(draft_steps);
    let ks = kctl.possible_ks();
    let max_k = ks.iter().copied().max().unwrap_or(1);
    let lookup_enabled = std::env::var("BARE_NO_LOOKUP").as_deref() != Ok("1");
    let is_dflash2 = matches!(dspark, crate::dflash2::SpecDrafter::Dflash2(_));
    let tree_enabled = is_dflash2 && std::env::var("BARE_NO_TREE").as_deref() != Ok("1");
    let host_accept = std::env::var("BARE_HOST_ACCEPT").as_deref() == Ok("1");
    let tree_policy = crate::dflash2::TreeDraftPolicy::from_env();
    let max_chain = if tree_enabled {
        (max_k + 1).max(tree_policy.max_nodes)
    } else {
        max_k + 1
    };
    if host_accept {
        if lookup_enabled {
            engine.prewarm_verify_graphs(2..=max_chain)?;
        } else if tree_enabled {
            engine.prewarm_verify_graphs(ks.iter().map(|&k| (k + 1).min(tree_policy.max_nodes)))?;
        } else {
            engine.prewarm_verify_graphs(ks.iter().map(|&k| k + 1))?;
        }
        if tree_enabled {
            engine.prewarm_tree_graphs(3..=tree_policy.max_nodes)?;
        }
    } else {
        let chains = if lookup_enabled {
            (2..=max_chain).collect::<Vec<_>>()
        } else if tree_enabled {
            ks.iter().map(|&k| (k + 1).min(tree_policy.max_nodes)).collect()
        } else {
            ks.iter().map(|&k| k + 1).collect()
        };
        engine.prewarm_accept_graphs(
            chains
                .into_iter()
                .map(|m| (m, false))
                .chain(
                    tree_enabled
                        .then_some(3..=tree_policy.max_nodes)
                        .into_iter()
                        .flatten()
                        .map(|m| (m, true)),
                ),
        )?;
    }
    if tree_enabled {
        if let crate::dflash2::SpecDrafter::Dflash2(d) = dspark {
            d.prewarm_tree_draft_graphs(engine, ks.iter().copied())?;
        }
    }
    dspark.prewarm_sampled_graphs(engine, ks.iter().copied())?;
    dspark.prewarm_draft_graphs(engine, ks)?;
    Ok(())
}

pub(crate) fn empty_generation(budget: usize, draft_steps: usize) -> Option<SpecGenOutput> {
    (budget == 0).then(|| SpecGenOutput { draft_steps, ..Default::default() })
}

// None means no input fits. Some(0) still verifies the anchor as a single target step.
pub(crate) fn draft_capacity(pos: usize, limit: usize, requested: usize) -> Option<usize> {
    limit.saturating_sub(pos).checked_sub(1).map(|room| requested.min(room))
}

fn accept_sample(p: f32, q: f32, u: f32) -> bool {
    p > 0.0 && q > 0.0 && u * q < p
}

// Fused acceptance stops before descending on EOS or budget. Count only those
// descents for reporting, retaining the host comparison for controller feedback.
fn reported_counts(committed: usize, stopped: bool, accepted: usize, examined: usize) -> (usize, usize) {
    if stopped { (committed - 1, committed - 1) } else { (accepted, examined) }
}

/// Greedy speculation with a full prompt for lookup when prefill reuses cached KV.
#[allow(clippy::too_many_arguments)] // decode-loop entry point: engine, drafter, tokens and per-request knobs
pub fn generate_speculative_with_lookup_history(
    engine: &mut InklingEngine,
    dspark: &mut crate::dflash2::SpecDrafter,
    prompt_ids: &[u32],
    lookup_history: &[u32],
    visual_spans: &[(usize, u64, usize)],
    max_new_tokens: usize,
    draft_steps: usize,
    on_tokens: &mut dyn FnMut(&[u32]) -> bool,
) -> Result<SpecGenOutput, String> {
    if let Some(empty) = empty_generation(max_new_tokens, draft_steps) {
        return Ok(empty);
    }
    if prompt_ids.is_empty() {
        return Err(String::from("prompt_ids cannot be empty"));
    }
    let mut kctl = DraftLenController::new(draft_steps);
    let cfg_draft_steps = if kctl.is_adaptive() { DRAFT_STEPS_AUTO } else { kctl.current() };
    let eos = engine.config().eos_token_id;
    let lookup_enabled = std::env::var("BARE_NO_LOOKUP").as_deref() != Ok("1");

    let t_pre = Instant::now();
    let first_tok = engine.prefill_chunked(prompt_ids, visual_spans, |eng, base_pos, taps, count| {
        dspark.commit_context(eng, taps, base_pos, count)
    })?;
    let mut lookup = lookup_enabled.then(|| {
        let mut index = crate::lookup::SuffixLookup::new(lookup_history);
        index.push_tokens(&[first_tok]);
        index
    });
    let prefill_ms = t_pre.elapsed().as_secs_f64() * 1000.0;

    let mut generated = Vec::with_capacity(max_new_tokens);
    generated.push(first_tok);
    if !on_tokens(&[first_tok]) || first_tok == eos || max_new_tokens == 1 {
        return Ok(SpecGenOutput {
            token_ids: generated,
            prefill_ms,
            decode_ms: 0.0,
            decode_tok_s: 0.0,
            steps: 0,
            lookup_steps: lookup_enabled.then_some(0),
            draft_steps: cfg_draft_steps,
            mean_draft_steps: 0.0,
            k_switches: 0,
            mean_accept_len: 1.0,
            accept_rate_pct: 0.0,
            accepted: 0,
            mean_tpot_ms: 0.0,
            median_tpot_ms: 0.0,
            mean_unique_experts_per_layer: 0.0,
            draft_ms: 0.0,
            verify_ms: 0.0,
            commit_ms: 0.0,
        });
    }

    engine.reset_unique_experts_counter();
    let mut cur_tok = first_tok;
    let mut steps = 0usize;
    let mut lookup_steps = 0usize;
    let mut total_accepted_draft = 0usize;
    let mut total_drafted = 0usize;
    let mut tpot_samples_ms: Vec<f64> = Vec::new();
    let mut draft_ms = 0.0;
    let mut verify_ms = 0.0;
    let mut commit_ms = 0.0;
    let is_dflash2 = matches!(dspark, crate::dflash2::SpecDrafter::Dflash2(_));
    let tree_enabled = is_dflash2 && std::env::var("BARE_NO_TREE").as_deref() != Ok("1");
    let host_accept = std::env::var("BARE_HOST_ACCEPT").as_deref() == Ok("1");
    let aggressive_lookup = std::env::var("BARE_LOOKUP_AGGRESSIVE").as_deref() == Ok("1");
    let tree_policy = crate::dflash2::TreeDraftPolicy::from_env();
    // Capture every verify and draft graph this run can use before timing starts (no kernels execute).
    let ks = kctl.possible_ks();
    let max_k = ks.iter().copied().max().unwrap_or(1);
    let max_chain = if tree_enabled {
        (max_k + 1).max(tree_policy.max_nodes)
    } else {
        max_k + 1
    };
    if host_accept {
        if lookup_enabled {
            engine.prewarm_verify_graphs(2..=max_chain)?;
        } else if tree_enabled {
            engine.prewarm_verify_graphs(ks.iter().map(|&k| (k + 1).min(tree_policy.max_nodes)))?;
        } else {
            engine.prewarm_verify_graphs(ks.iter().map(|&k| k + 1))?;
        }
        if tree_enabled {
            engine.prewarm_tree_graphs(3..=tree_policy.max_nodes)?;
        }
    } else {
        let chains = if lookup_enabled {
            (2..=max_chain).collect::<Vec<_>>()
        } else if tree_enabled {
            ks.iter().map(|&k| (k + 1).min(tree_policy.max_nodes)).collect()
        } else {
            ks.iter().map(|&k| k + 1).collect()
        };
        engine.prewarm_accept_graphs(
            chains
                .into_iter()
                .map(|m| (m, false))
                .chain(tree_enabled.then_some(3..=tree_policy.max_nodes).into_iter().flatten().map(|m| (m, true))),
        )?;
    }
    if tree_enabled {
        if let crate::dflash2::SpecDrafter::Dflash2(d) = dspark {
            d.prewarm_tree_draft_graphs(engine, ks.iter().copied())?;
        }
    } else {
        dspark.prewarm_draft_graphs(engine, ks)?;
    }
    let mut recent: Vec<(usize, usize)> = Vec::with_capacity(8);
    let mut sum_k = 0usize;
    let t_dec = Instant::now();

    while generated.len() < max_new_tokens {
        let base_pos = engine.pos();
        let t_step = Instant::now();
        let Some(requested_k) = draft_capacity(base_pos, engine.max_seq_len(), kctl.current()) else {
            break;
        };
        let t0 = Instant::now();
        let proposal = lookup.as_ref().filter(|_| requested_k > 0).and_then(|index| {
            if is_dflash2 && !aggressive_lookup {
                index.propose_skip_drafter(requested_k)
            } else {
                index.propose(requested_k)
            }
        });
        let from_lookup = proposal.is_some();
        let (toks, parents, k_steps) = if requested_k == 0 {
            (vec![cur_tok], vec![-1], 0)
        } else if let Some(continuation) = proposal {
            let mut v = Vec::with_capacity(continuation.len() + 1);
            v.push(cur_tok);
            v.extend_from_slice(continuation);
            let p: Vec<i32> = (0..v.len() as i32).map(|j| j - 1).collect();
            let k = continuation.len();
            lookup_steps += 1;
            (v, p, k)
        } else if tree_enabled {
            let dt = dspark.draft_tree(engine, cur_tok, base_pos, requested_k)?;
            let recent_accept = if recent.is_empty() {
                0.0
            } else {
                let (a, e) = recent.iter().fold((0, 0), |(a, e), &(x, y)| (a + x, e + y));
                if e == 0 { 1.0 } else { a as f64 / e as f64 }
            };
            let (v, p) = tree_policy.build_capped(&dt, recent_accept, engine.max_seq_len() - base_pos);
            (v, p, requested_k)
        } else {
            let v = dspark.draft_block(engine, cur_tok, base_pos, requested_k)?;
            let p: Vec<i32> = (0..v.len() as i32).map(|j| j - 1).collect();
            let k = v.len() - 1;
            (v, p, k)
        };
        let is_tree = parents.iter().enumerate().any(|(j, &p)| p != j as i32 - 1);
        draft_ms += t0.elapsed().as_secs_f64() * 1000.0;
        dspark.show_xray(&toks, Some(&parents), from_lookup, on_tokens);

        let step_start_idx = generated.len();
        let (n_commit, taps, accepted, examined, mut hit_eos) = if host_accept {
            let t1 = Instant::now();
            let (argmax_ids, taps) = if is_tree {
                engine.verify_tree_argmax(&toks, &parents)?
            } else {
                engine.verify_block_argmax(&toks)?
            };
            verify_ms += t1.elapsed().as_secs_f64() * 1000.0;

            let mut path = Vec::with_capacity(8);
            path.push(0usize);
            let mut accepted = 0usize;
            let mut examined = 0usize;
            let mut hit_eos = false;

            loop {
                let cur = *path.last().unwrap();
                let target_tok = argmax_ids[cur];
                generated.push(target_tok);
                if target_tok == eos || generated.len() >= max_new_tokens {
                    if (0..toks.len()).any(|c| parents[c] == cur as i32 && toks[c] == target_tok) {
                        examined += 1;
                        accepted += 1;
                    } else if (0..toks.len()).any(|c| parents[c] == cur as i32) {
                        examined += 1;
                    }
                    hit_eos = true;
                    break;
                }
                let has_children = (0..toks.len()).any(|c| parents[c] == cur as i32);
                if !has_children {
                    break;
                }
                examined += 1;
                if let Some(c) = (0..toks.len()).find(|&c| parents[c] == cur as i32 && toks[c] == target_tok) {
                    accepted += 1;
                    path.push(c);
                } else {
                    break;
                }
            }

            let n_commit = path.len();
            let t2 = Instant::now();
            if is_tree {
                engine.commit_verified_tree(&path)?;
            } else {
                engine.commit_verified(n_commit)?;
            }
            let committed: Vec<u32> = path.iter().map(|&n| toks[n]).collect();
            engine.record_committed_tokens(&committed, !visual_spans.is_empty());
            commit_ms += t2.elapsed().as_secs_f64() * 1000.0;
            (n_commit, taps, accepted, examined, hit_eos)
        } else {
            let t1 = Instant::now();
            let out = engine.verify_accept_commit(
                &toks,
                is_tree.then_some(&parents[..]),
                eos,
                max_new_tokens - generated.len(),
            )?;
            verify_ms += t1.elapsed().as_secs_f64() * 1000.0;
            generated.extend_from_slice(&out.emitted);
            let accepted = out.path.len() - 1;
            let last = *out.path.last().unwrap();
            let last_has_children = parents.contains(&(last as i32));
            let examined = accepted + usize::from(!out.hit_stop && last_has_children);
            (out.path.len(), out.taps, accepted, examined, out.hit_stop)
        };

        let (reported_accepted, reported_examined) = reported_counts(n_commit, hit_eos, accepted, examined);
        if !on_tokens(&generated[step_start_idx..]) {
            hit_eos = true;
        }

        let emitted = generated.len() - step_start_idx;
        let t2 = Instant::now();
        dspark.commit_decode_context(engine, taps, base_pos, n_commit, hit_eos)?;
        commit_ms += t2.elapsed().as_secs_f64() * 1000.0;

        let step_ms = t_step.elapsed().as_secs_f64() * 1000.0;
        let per_tok_ms = step_ms / emitted.max(1) as f64;
        for _ in 0..emitted {
            tpot_samples_ms.push(per_tok_ms);
        }

        total_accepted_draft += reported_accepted;
        total_drafted += reported_examined;
        if let Some(index) = lookup.as_mut() {
            // The shifted target outputs include the next anchor. Never index rejected candidates.
            index.push_tokens(&generated[step_start_idx..]);
            if from_lookup {
                index.observe(accepted, k_steps);
            }
        }
        kctl.observe(accepted, examined);
        if recent.len() == 8 {
            recent.remove(0);
        }
        recent.push((accepted, examined));
        sum_k += k_steps;
        steps += 1;
        cur_tok = *generated.last().unwrap();
        if hit_eos {
            break;
        }
    }

    let decode_ms = t_dec.elapsed().as_secs_f64() * 1000.0;
    let decode_toks = generated.len().saturating_sub(1);
    let decode_tok_s = if decode_ms > 0.0 {
        decode_toks as f64 / (decode_ms / 1000.0)
    } else {
        0.0
    };
    let mean_accept_len = if steps > 0 {
        decode_toks as f64 / steps as f64
    } else {
        0.0
    };
    let accept_rate_pct = if total_drafted > 0 {
        (total_accepted_draft as f64 / total_drafted as f64) * 100.0
    } else {
        0.0
    };
    let mean_tpot_ms = if decode_toks > 0 {
        decode_ms / decode_toks as f64
    } else {
        0.0
    };
    let median_tpot_ms = if tpot_samples_ms.is_empty() {
        0.0
    } else {
        tpot_samples_ms.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let mid = tpot_samples_ms.len() / 2;
        if tpot_samples_ms.len().is_multiple_of(2) {
            0.5 * (tpot_samples_ms[mid - 1] + tpot_samples_ms[mid])
        } else {
            tpot_samples_ms[mid]
        }
    };
    let eff_layers = engine.config().text_config.effective_num_layers();
    let mean_unique_experts_per_layer = if steps > 0 && eff_layers > 0 {
        engine.unique_experts_total() as f64 / (steps * eff_layers) as f64
    } else {
        0.0
    };

    Ok(SpecGenOutput {
        token_ids: generated,
        prefill_ms,
        decode_ms,
        decode_tok_s,
        steps,
        lookup_steps: lookup_enabled.then_some(lookup_steps),
        draft_steps: cfg_draft_steps,
        mean_draft_steps: if steps > 0 { sum_k as f64 / steps as f64 } else { 0.0 },
        k_switches: kctl.switches(),
        mean_accept_len,
        accept_rate_pct,
        accepted: total_accepted_draft,
        mean_tpot_ms,
        median_tpot_ms,
        mean_unique_experts_per_layer,
        draft_ms,
        verify_ms,
        commit_ms,
    })
}

#[allow(clippy::too_many_arguments)] // decode-loop entry point: engine, drafter, tokens and per-request knobs
pub fn generate_speculative_sampled_stream(
    engine: &mut InklingEngine,
    dspark: &mut crate::dflash2::SpecDrafter,
    prompt_ids: &[u32],
    context: &[u32],
    visual_spans: &[(usize, u64, usize)],
    max_new_tokens: usize,
    draft_steps: usize,
    sampling: &crate::sampling::SamplingParams,
    on_tokens: &mut dyn FnMut(&[u32]) -> bool,
) -> Result<SpecGenOutput, String> {
    if let Some(empty) = empty_generation(max_new_tokens, draft_steps) {
        return Ok(empty);
    }
    if sampling.is_greedy() {
        return generate_speculative_multimodal_stream(
            engine,
            dspark,
            prompt_ids,
            visual_spans,
            max_new_tokens,
            draft_steps,
            on_tokens,
        );
    }
    if prompt_ids.is_empty() {
        return Err(String::from("prompt_ids cannot be empty"));
    }
    let mut kctl = DraftLenController::new(draft_steps);
    let cfg_draft_steps = if kctl.is_adaptive() { DRAFT_STEPS_AUTO } else { kctl.current() };
    let eos = engine.config().eos_token_id;
    let unpadded = engine.config().text_config.unpadded_vocab_size;
    let mut rng = crate::sampling::Rng::from_seed(sampling.seed);

    let t_pre = Instant::now();
    let _ = engine.prefill_chunked(prompt_ids, visual_spans, |eng, base_pos, taps, count| {
        dspark.commit_context(eng, taps, base_pos, count)
    })?;
    let mut history = sampling.history(context);
    let first_tok = sampling.sample(engine.prefill_logits(), unpadded, &history, &mut rng);
    history.push(first_tok);
    let prefill_ms = t_pre.elapsed().as_secs_f64() * 1000.0;

    let mut generated = Vec::with_capacity(max_new_tokens);
    generated.push(first_tok);
    if !on_tokens(&[first_tok]) || first_tok == eos || max_new_tokens == 1 {
        return Ok(SpecGenOutput {
            token_ids: generated,
            prefill_ms,
            decode_ms: 0.0,
            decode_tok_s: 0.0,
            steps: 0,
            lookup_steps: None,
            draft_steps: cfg_draft_steps,
            mean_draft_steps: 0.0,
            k_switches: 0,
            mean_accept_len: 1.0,
            accept_rate_pct: 0.0,
            accepted: 0,
            mean_tpot_ms: 0.0,
            median_tpot_ms: 0.0,
            mean_unique_experts_per_layer: 0.0,
            draft_ms: 0.0,
            verify_ms: 0.0,
            commit_ms: 0.0,
        });
    }

    engine.reset_unique_experts_counter();
    let mut cur_tok = first_tok;
    let mut steps = 0usize;
    let mut total_accepted_draft = 0usize;
    let mut total_drafted = 0usize;
    let mut tpot_samples_ms: Vec<f64> = Vec::new();
    let mut draft_ms = 0.0;
    let mut verify_ms = 0.0;
    let mut commit_ms = 0.0;
    // Capture every verify graph this run can use before timing starts (no kernels execute).
    engine.prewarm_verify_graphs(kctl.possible_ks().into_iter().map(|k| k + 1))?;
    dspark.prewarm_sampled_graphs(engine, kctl.possible_ks())?;
    let mut sum_k = 0usize;
    let t_dec = Instant::now();

    while generated.len() < max_new_tokens {
        let base_pos = engine.pos();
        let t_step = Instant::now();
        let Some(k_steps) = draft_capacity(base_pos, engine.max_seq_len(), kctl.current()) else {
            break;
        };
        let accepted_before = total_accepted_draft;
        let drafted_before = total_drafted;
        let t0 = Instant::now();
        let (draft, q_probs) = if k_steps == 0 {
            (vec![cur_tok], Vec::new())
        } else {
            dspark.draft_block_sampled(engine, cur_tok, base_pos, k_steps, sampling, &mut rng)?
        };
        let k_steps = draft.len() - 1;
        draft_ms += t0.elapsed().as_secs_f64() * 1000.0;
        dspark.show_xray(&draft, None, false, on_tokens);

        let t1 = Instant::now();
        let (_argmax_ids, taps) = engine.verify_block_argmax(&draft)?;
        verify_ms += t1.elapsed().as_secs_f64() * 1000.0;

        let mut accepted_in_step = 0usize;
        let mut hit_eos = false;
        let mut next_anchor = 0u32;
        let step_start_idx = generated.len();

        if k_steps == 0 {
            next_anchor = sampling.sample(engine.logits_row_slice(0), unpadded, &history, &mut rng);
            generated.push(next_anchor);
            accepted_in_step = 1;
            hit_eos = true; // Anchor consumed the final context slot.
        }

        for i in 0..k_steps {
            // Row i follows the anchor and the i accepted drafts `draft[1..=i]`.
            let p_i = sampling.probs(engine.logits_row_slice(i), unpadded, &history, &draft[1..=i]);
            let x = draft[i + 1] as usize;
            let q_x = q_probs[i].get(x).copied().unwrap_or(0.0);
            let p_x = p_i.get(x).copied().unwrap_or(0.0);
            let u = rng.next_f32();
            total_drafted += 1;

            if accept_sample(p_x, q_x, u) {
                let tok = draft[i + 1];
                accepted_in_step += 1;
                generated.push(tok);
                next_anchor = tok;
                total_accepted_draft += 1;
                if tok == eos || generated.len() >= max_new_tokens {
                    hit_eos = true;
                    break;
                }
                if i + 1 == k_steps {
                    let p_bonus = sampling.probs(
                        engine.logits_row_slice(k_steps),
                        unpadded,
                        &history,
                        &draft[1..=k_steps],
                    );
                    let bonus_tok = crate::sampling::sample_from_probs(&p_bonus, &mut rng);
                    accepted_in_step += 1;
                    generated.push(bonus_tok);
                    next_anchor = bonus_tok;
                    if bonus_tok == eos || generated.len() >= max_new_tokens {
                        hit_eos = true;
                    }
                }
            } else {
                let res_tok = crate::sampling::sample_residual(&p_i, &q_probs[i], &mut rng);
                accepted_in_step += 1;
                generated.push(res_tok);
                next_anchor = res_tok;
                if res_tok == eos || generated.len() >= max_new_tokens {
                    hit_eos = true;
                }
                break;
            }
        }

        history.extend(&generated[step_start_idx..]);
        if !on_tokens(&generated[step_start_idx..]) {
            hit_eos = true;
        }

        let t2 = Instant::now();
        engine.commit_verified(accepted_in_step)?;
        engine.record_committed_tokens(&draft[..accepted_in_step], false);
        dspark.commit_decode_context(engine, taps, base_pos, accepted_in_step, hit_eos)?;
        commit_ms += t2.elapsed().as_secs_f64() * 1000.0;

        let step_ms = t_step.elapsed().as_secs_f64() * 1000.0;
        let per_tok_ms = step_ms / accepted_in_step.max(1) as f64;
        for _ in 0..accepted_in_step {
            tpot_samples_ms.push(per_tok_ms);
        }

        kctl.observe(total_accepted_draft - accepted_before, total_drafted - drafted_before);
        sum_k += k_steps;
        steps += 1;
        cur_tok = next_anchor;
        if hit_eos {
            break;
        }
    }

    let decode_ms = t_dec.elapsed().as_secs_f64() * 1000.0;
    let decode_toks = generated.len().saturating_sub(1);
    let decode_tok_s = if decode_ms > 0.0 {
        decode_toks as f64 / (decode_ms / 1000.0)
    } else {
        0.0
    };
    let mean_accept_len = if steps > 0 {
        decode_toks as f64 / steps as f64
    } else {
        0.0
    };
    let accept_rate_pct = if total_drafted > 0 {
        (total_accepted_draft as f64 / total_drafted as f64) * 100.0
    } else {
        0.0
    };
    let mean_tpot_ms = if decode_toks > 0 {
        decode_ms / decode_toks as f64
    } else {
        0.0
    };
    let median_tpot_ms = if tpot_samples_ms.is_empty() {
        0.0
    } else {
        tpot_samples_ms.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let mid = tpot_samples_ms.len() / 2;
        if tpot_samples_ms.len().is_multiple_of(2) {
            0.5 * (tpot_samples_ms[mid - 1] + tpot_samples_ms[mid])
        } else {
            tpot_samples_ms[mid]
        }
    };
    let eff_layers = engine.config().text_config.effective_num_layers();
    let mean_unique_experts_per_layer = if steps > 0 && eff_layers > 0 {
        engine.unique_experts_total() as f64 / (steps * eff_layers) as f64
    } else {
        0.0
    };

    Ok(SpecGenOutput {
        token_ids: generated,
        prefill_ms,
        decode_ms,
        decode_tok_s,
        steps,
        lookup_steps: None,
        draft_steps: cfg_draft_steps,
        mean_draft_steps: if steps > 0 { sum_k as f64 / steps as f64 } else { 0.0 },
        k_switches: kctl.switches(),
        mean_accept_len,
        accept_rate_pct,
        accepted: total_accepted_draft,
        mean_tpot_ms,
        median_tpot_ms,
        mean_unique_experts_per_layer,
        draft_ms,
        verify_ms,
        commit_ms,
    })
}


/// Result of generation constrained by a request-local JSON grammar.
#[derive(Default)]
pub struct StructuredGenOutput {
    pub completion_tokens: usize,
    pub decode_tok_s: f64,
    pub steps: usize,
    pub accepted: usize,
    pub examined: usize,
    pub drafted: usize,
    pub stopped: bool,
}

/// A verified block commits the input anchor and matching candidate prefix.
/// Its last emitted token is the anchor for the next block.
#[allow(clippy::too_many_arguments)] // decode-loop entry point: engine, drafter, tokens and per-request knobs
pub(crate) fn select_structured_rows<'a>(
    sampler: &mut crate::structured::StructuredSampler<'_>,
    sampling: &crate::sampling::SamplingParams,
    vocab: usize,
    draft: &[u32],
    gpu_argmax: &[u32],
    proposal_probs: &[Vec<f32>],
    remaining: usize,
    logits: impl Fn(usize) -> &'a [f32],
    rng: &mut crate::sampling::Rng,
    tap: &crate::xray::Tap,
    on_event: &mut dyn FnMut(crate::structured::StructuredEvent) -> bool,
) -> Result<(Vec<u32>, usize, usize, bool), String> {
    use crate::sampling::{sample_from_probs, sample_residual};
    use crate::structured::StructuredEvent;

    let mut emitted = Vec::with_capacity(draft.len().min(remaining));
    let mut accepted = 0;
    let mut examined = 0;
    let mut stopped = false;
    for row in 0..draft.len().min(remaining) {
        let candidate = draft.get(row + 1).copied();
        let (token, matched) = if let (Some(token), Some(q)) = (candidate, proposal_probs.get(row)) {
            let p = sampler.probabilities(logits(row), vocab, sampling)?;
            let id = token as usize;
            let q_x = q[id];
            let p_x = p.get(id).copied().unwrap_or(0.0);
            if p_x > 0.0 && accept_sample(p_x, q_x, rng.next_f32()) {
                (token, true)
            } else {
                (sample_residual(&p, q, rng), false)
            }
        } else if sampling.is_greedy() {
            let token = match gpu_argmax.get(row).copied() {
                Some(top) if (top as usize) < vocab && sampler.allows(top) => top,
                _ => sampler.next(logits(row), vocab, sampling)?,
            };
            (token, candidate == Some(token))
        } else {
            let p = sampler.probabilities(logits(row), vocab, sampling)?;
            (sample_from_probs(&p, rng), false)
        };
        if candidate.is_some() {
            examined += 1;
            accepted += usize::from(matched);
        }
        emitted.push(token);
        tap.emitted(token);
        let event = sampler.accept(token)?;
        let at_end = matches!(event, StructuredEvent::End);
        stopped = !on_event(event) || at_end || sampler.closed();
        if stopped || !matched {
            break;
        }
    }
    Ok((emitted, accepted, examined, stopped))
}

/// Greedy grammar verification, or exact sampled rejection with a proposal
/// distribution conditioned on the same grammar and candidate prefix.
#[allow(clippy::too_many_arguments)] // decode-loop entry point: engine, drafter, tokens and per-request knobs
pub fn generate_speculative_structured_stream(
    engine: &mut InklingEngine,
    drafter: &mut crate::dflash2::SpecDrafter,
    prompt: &[u32],
    history: &[u32],
    visual_spans: &[(usize, u64, usize)],
    max_tokens: usize,
    draft_steps: usize,
    sampling: &crate::sampling::SamplingParams,
    sampler: &mut crate::structured::StructuredSampler<'_>,
    on_event: &mut dyn FnMut(crate::structured::StructuredEvent) -> bool,
) -> Result<StructuredGenOutput, String> {
    use crate::sampling::{sample_from_probs, Rng};
    use crate::structured::StructuredEvent;

    let mut result = StructuredGenOutput::default();
    if max_tokens == 0 {
        return Ok(result);
    }
    engine.prefill_chunked(prompt, visual_spans, |engine, pos, taps, count| {
        drafter.commit_context(engine, taps, pos, count)
    })?;
    let vocab = engine.config().text_config.unpadded_vocab_size;
    if sampling.has_penalties() {
        sampler.set_history(sampling.history(history));
    }
    let mut anchor = sampler.next(engine.prefill_logits(), vocab, sampling)?;
    let first = sampler.accept(anchor)?;
    drafter.tap().emitted(anchor);
    let at_end = matches!(first, StructuredEvent::End);
    result.completion_tokens = 1;
    result.stopped = !on_event(first) || at_end || sampler.closed();
    if result.stopped || max_tokens == 1 {
        result.stopped |= sampler.complete();
        return Ok(result);
    }

    let greedy = sampling.is_greedy();
    let mut rng = Rng::from_seed(sampling.seed.map(|s| s ^ 0x4c8d_a60b_75d3_783d));
    let mut proposal_rng = Rng::from_seed(Some(rng.next_u64()));
    let mut lookup = (greedy && std::env::var("BARE_NO_LOOKUP").as_deref() != Ok("1")).then(|| {
        let mut index = crate::lookup::SuffixLookup::new(history);
        index.push_tokens(&[anchor]);
        index
    });
    let mut kctl = DraftLenController::new(draft_steps);
    let ks = kctl.possible_ks();
    engine.prewarm_verify_graphs(1..=ks.iter().copied().max().unwrap_or(1) + 1)?;
    if greedy {
        drafter.prewarm_draft_graphs(engine, ks)?;
    } else {
        drafter.prewarm_sampled_graphs(engine, ks)?;
    }
    let started = Instant::now();

    while result.completion_tokens < max_tokens && engine.pos() < engine.max_seq_len() {
        let pos = engine.pos();
        let remaining = max_tokens - result.completion_tokens;
        let k = kctl.current().min(engine.max_seq_len() - pos - 1).min(remaining);
        let mut proposal_probs = Vec::new();
        let mut from_lookup = false;
        let mut draft = vec![anchor];
        if k > 0 && greedy {
            if let Some(continuation) = lookup.as_ref().and_then(|index| index.propose_skip_drafter(k)) {
                draft.extend_from_slice(continuation);
                from_lookup = true;
            } else {
                draft = drafter.draft_block(engine, anchor, pos, k)?;
            }
        } else if k > 0 {
            let (_, probabilities) = drafter.draft_block_sampled(engine, anchor, pos, k, sampling, &mut proposal_rng)?;
            let mut proposed = sampler.fork();
            for mut q in probabilities.into_iter().take(k) {
                q.resize(vocab, 0.0);
                if !proposed.mask_proposal(&mut q) { break; }
                let candidate = sample_from_probs(&q, &mut proposal_rng);
                let event = proposed.accept(candidate)?;
                draft.push(candidate);
                proposal_probs.push(q);
                if matches!(event, StructuredEvent::End) || proposed.closed() { break; }
            }
        }

        drafter.propose_xray(&draft, None, from_lookup);
        let (argmax_ids, taps) = engine.verify_block_argmax(&draft)?;
        let (emitted, accepted, examined, stopped) = select_structured_rows(
            sampler, sampling, vocab, &draft, &argmax_ids, &proposal_probs, remaining,
            |row| engine.logits_row_slice(row), &mut rng, drafter.tap(), on_event,
        )?;
        let commit = emitted.len();
        anchor = *emitted.last().ok_or("structured verification produced no tokens")?;
        result.completion_tokens += commit;
        result.steps += 1;
        result.accepted += accepted;
        result.examined += examined;
        result.drafted += draft.len() - 1;
        result.stopped = stopped;
        let final_step = stopped || result.completion_tokens >= max_tokens || pos + commit >= engine.max_seq_len();

        engine.commit_verified(commit)?;
        engine.record_committed_tokens(&draft[..commit], !visual_spans.is_empty());
        drafter.commit_decode_context(engine, taps, pos, commit, final_step)?;
        if let Some(index) = &mut lookup {
            index.push_tokens(&emitted);
            if from_lookup {
                index.observe(accepted, draft.len() - 1);
            }
        }
        kctl.observe(accepted, examined);
        if final_step { break; }
    }

    result.stopped |= sampler.complete();
    let elapsed = started.elapsed().as_secs_f64();
    if elapsed > 0.0 {
        result.decode_tok_s = result.completion_tokens.saturating_sub(1) as f64 / elapsed;
    }
    Ok(result)
}

#[cfg(test)]
mod adaptive_k_tests {
    use super::*;

    #[test]
    fn context_tail_reserves_anchor_and_preserves_full_width() {
        for k in 1..=7 {
            assert_eq!(draft_capacity(64, 64, k), None);
            assert_eq!(draft_capacity(65, 64, k), None);
            for remaining in 1..=8 {
                let actual = draft_capacity(64 - remaining, 64, k).unwrap();
                assert_eq!(actual + 1, remaining.min(k + 1));
                assert_eq!(actual == 0, remaining == 1);
            }
        }
    }

    #[test]
    fn zero_budget_returns_no_output() {
        let out = empty_generation(0, 7).unwrap();
        assert!(out.token_ids.is_empty());
        assert_eq!((out.steps, out.accepted, out.draft_steps), (0, 0, 7));
        assert!(empty_generation(1, 7).is_none());
    }

    #[test]
    fn strict_sample_boundaries() {
        assert!(!accept_sample(0.0, 0.5, 0.0));
        assert!(!accept_sample(0.25, 0.0, 0.0));
        assert!(accept_sample(0.25, 0.5, 0.5_f32.next_down()));
        assert!(!accept_sample(0.25, 0.5, 0.5));
        assert!(!accept_sample(0.25, 0.5, 0.5_f32.next_up()));
    }

    #[test]
    fn terminal_host_and_fused_counts_exclude_uncommitted_comparisons() {
        for depth in 0..8 {
            let fused = reported_counts(depth + 1, true, depth, depth);
            for matched in [0, 1] {
                assert_eq!(reported_counts(depth + 1, true, depth + matched, depth + 1), fused);
            }
            assert_eq!(fused, (depth, depth));
            assert_eq!(reported_counts(depth + 1, false, depth, depth + 1), (depth, depth + 1));
        }
    }

    #[test]
    fn fixed_mode_never_changes() {
        let mut c = DraftLenController::new(6);
        assert!(!c.is_adaptive());
        for _ in 0..20 {
            c.observe(0, 1);
        }
        assert_eq!(c.current(), 6);
        assert_eq!(c.switches(), 0);
        assert_eq!(c.possible_ks(), vec![6]);
    }

    #[test]
    fn auto_starts_at_five_and_waits_for_min_window() {
        let mut c = DraftLenController::new(DRAFT_STEPS_AUTO);
        assert_eq!(c.current(), 5);
        for _ in 0..ADAPT_MIN_STEPS - 1 {
            c.observe(5, 5);
            assert_eq!(c.current(), 5);
        }
        c.observe(5, 5);
        assert_eq!(c.current(), 7);
    }

    #[test]
    fn auto_steps_down_and_recovers() {
        let mut c = DraftLenController::new(DRAFT_STEPS_AUTO);
        for _ in 0..8 {
            c.observe(7, 7);
        }
        assert_eq!(c.current(), 7);
        // 1 of 2 examined per step -> 50%: K = 5.
        for _ in 0..8 {
            c.observe(1, 2);
        }
        assert_eq!(c.current(), 5);
        // 0 of 1 -> 0%: K = 4.
        for _ in 0..8 {
            c.observe(0, 1);
        }
        assert_eq!(c.current(), 4);
        // 3 of 4 -> 75%: hold band, but recover from 4 to 5.
        for _ in 0..8 {
            c.observe(3, 4);
        }
        assert_eq!(c.current(), 5);
        // Window fully replaced: rolling rate is exactly 75%.
        assert!((c.rolling_accept().unwrap() - 0.75).abs() < 1e-12);
    }

    #[test]
    fn hold_band_keeps_seven() {
        let mut c = DraftLenController::new(DRAFT_STEPS_AUTO);
        for _ in 0..8 {
            c.observe(7, 7);
        }
        for _ in 0..8 {
            c.observe(4, 5); // 80%
        }
        assert_eq!(c.current(), 7);
        assert_eq!(c.switches(), 1);
    }
}

#[cfg(test)]
mod cooled_draft_tests {
    use crate::sampling::{
        assert_cooled_draft_rejection_exactness, configured_draft_temp_scale, draft_temp_scale_test_lock,
        parse_draft_temp_scale, validate_draft_temp_scale_env, DraftTempScaleEnvGuard, SamplingParams,
        DEFAULT_DRAFT_TEMP_SCALE, DRAFT_TEMP_SCALE_ENV,
    };

    #[test]
    fn dspark_draft_temp_scale_env_and_proposal_params() {
        assert_eq!(parse_draft_temp_scale("0.85").unwrap(), 0.85);
        assert_eq!(parse_draft_temp_scale("2.0").unwrap(), 2.0);
        for bad in ["0.0", "-0.5", "2.01", "NaN", "inf", ""] {
            assert!(parse_draft_temp_scale(bad).is_err(), "expected parse error for {bad:?}");
        }

        let _lock = draft_temp_scale_test_lock();
        {
            let _env = DraftTempScaleEnvGuard::set(None);
            assert_eq!(validate_draft_temp_scale_env().unwrap(), None);
            assert_eq!(configured_draft_temp_scale(false), DEFAULT_DRAFT_TEMP_SCALE);
            assert_eq!(configured_draft_temp_scale(true), 1.0);

            let unseeded = SamplingParams {
                temperature: 1.0,
                top_p: 0.95,
                top_k: 20,
                seed: None,
                ..Default::default()
            };
            let draft = unseeded.draft_proposal_params();
            assert!((draft.temperature - 0.85).abs() < 1e-6);
            assert_eq!(draft.top_p, 0.95);
            assert_eq!(draft.top_k, 20);
            assert_eq!(draft.seed, None);

            let seeded = SamplingParams { temperature: 1.0, seed: Some(42), top_p: 0.9, ..Default::default() };
            let seeded_draft = seeded.draft_proposal_params();
            assert_eq!(seeded_draft.temperature, 1.0);
            assert_eq!(seeded_draft.top_p, 0.9);
            assert_eq!(seeded_draft.seed, Some(42));

            let greedy = SamplingParams { temperature: 0.0, seed: None, ..Default::default() };
            assert_eq!(greedy.draft_proposal_params().temperature, 0.0);
        }
        {
            let _env = DraftTempScaleEnvGuard::set(Some(""));
            assert_eq!(validate_draft_temp_scale_env().unwrap(), None);
        }
        for bad in ["0.0", "-1", "2.01", "NaN", "inf"] {
            let _env = DraftTempScaleEnvGuard::set(Some(bad));
            assert!(validate_draft_temp_scale_env().is_err(), "{DRAFT_TEMP_SCALE_ENV}={bad}");
        }
    }

    #[test]
    fn dspark_cooled_draft_rejection_sampling_is_lossless() {
        let _lock = draft_temp_scale_test_lock();
        assert_cooled_draft_rejection_exactness("dspark");
    }
}
