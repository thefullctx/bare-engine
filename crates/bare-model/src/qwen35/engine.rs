use super::{config::*, *};
#[cfg(test)]
use crate::engine::argmax_f32;
use crate::xray::{Proposal, Source, Tap};
use crate::BareModelEngine;
use bare_cuda::qwen35_kernels::*;
use bare_cuda::{
    copy_device_async, copy_from_device_sync, copy_to_device_sync, CudaContext, CudaError,
    CudaStream, DeviceBuffer,
};
use bare_runtime::mem_guard::MemoryGuard;
use std::path::Path;

pub const PREFILL_CHUNK: usize = 2048;
const CUDA_ERROR_OUT_OF_MEMORY: i32 = 2;
mod draft;
mod flash;
mod prefix;
mod solo;
use draft::Draft;
use flash::Flash;
use solo::{Solo, Pass};

enum Drafter<'a> {
    Flash(&'a Path),
    Solo(&'a Path),
}

fn cuda(e: CudaError) -> String {
    e.to_string()
}

fn sampleable_argmax(scores: &[f32], vocab_size: usize) -> u32 {
    blocked_argmax(&scores[..vocab_size]) as u32
}

fn blocked_argmax(scores: &[f32]) -> usize {
    let mut best = f32::NEG_INFINITY;
    let mut index = 0;
    let (blocks, tail) = scores.as_chunks::<16>();
    for (i, block) in blocks.iter().enumerate() {
        // A non-short-circuit comparison lets LLVM screen a cache line with
        // SIMD. Scan winning lines in order to keep first ties and skip NaNs.
        if block.iter().fold(false, |any, &x| any | (x > best)) {
            for (j, &x) in block.iter().enumerate() {
                if x > best {
                    best = x;
                    index = i * 16 + j;
                }
            }
        }
    }
    for (j, &x) in tail.iter().enumerate() {
        if x > best {
            best = x;
            index = blocks.len() * 16 + j;
        }
    }
    index
}

#[cfg(test)]
#[test]
fn logit_blocks_keep_first_winner_across_ties_nans_and_short_tails() {
    let mut scores = vec![f32::NEG_INFINITY; 83];
    for (i, value) in [
        (0, f32::NAN), (15, -0.), (16, 0.), (31, f32::NAN), (32, 1.),
        (47, 1.), (59, 2.), (60, 2.), (80, 3.), (81, f32::INFINITY),
    ] {
        scores[i] = value;
    }
    for n in 0..=scores.len() {
        assert_eq!(blocked_argmax(&scores[..n]), argmax_f32(&scores[..n]), "n={n}");
    }
}

#[cfg(test)]
#[test]
fn high_padding_scores_are_excluded_from_generation() {
    let mut scores = vec![0.; VOCAB];
    scores[248_076] = 100.;
    scores[248_077] = 200.;
    scores[VOCAB - 1] = 300.;
    assert_eq!(sampleable_argmax(&scores, 248_077), 248_076);
    let probs = crate::sampling::logits_to_probs(&scores, 248_077, 1., 1.);
    assert_eq!(probs.len(), 248_077);
    assert_eq!(argmax_f32(&probs), 248_076);
}

/// Optional one-row layouts, indexed by the same tensor IDs as the original weights.
struct DecodeCache {
    arena: DeviceBuffer,
    pointers: Vec<Option<u64>>,
}

impl DecodeCache {
    fn build(
        bytes: u64,
        binding: &Qwen35Binding<'_>,
        weights: &DeviceBuffer,
        kernels: &Qwen35Kernels,
        stream: &CudaStream,
    ) -> Result<Option<Self>, CudaError> {
        if bytes == 0 {
            return Ok(None);
        }
        // The live memory ceiling can change during upload. Only the extra
        // layout is optional; propagate any other CUDA error.
        let arena = match DeviceBuffer::alloc(bytes as usize) {
            Err(e) if e.code == CUDA_ERROR_OUT_OF_MEMORY => return Ok(None),
            result => result?,
        };
        let mut pointers = vec![None; binding.tensors().len()];
        let mut offset = 0;
        for (slot, entry) in pointers.iter_mut().zip(binding.tensors()) {
            let Some(layout) = entry.decode_layout() else { continue };
            let dst = arena.as_device_ptr() + offset;
            let src = weights.as_device_ptr() + entry.offset;
            offset += layout.bytes();
            assert!(offset <= bytes);
            unsafe {
                match layout {
                    DecodeLayout::Fp8(n) => kernels.cache_fp8_decode(stream, src, n as u32, dst)?,
                    DecodeLayout::Scales => kernels.cache_nvfp4_scales(stream, src, dst)?,
                }
            }
            *slot = Some(dst);
        }
        stream.synchronize()?;
        Ok(Some(Self { arena, pointers }))
    }
}

/// One sequence, one ordered CUDA stream. The context outlives every allocation.
pub struct Qwen35Engine {
    // Graphs retain device addresses. Drop them before the stream and arenas.
    flash: Option<Flash>,
    flash_active: bool,
    solo: Option<Solo>,
    solo_active: bool,
    decode_graphs: Vec<std::sync::OnceLock<bare_cuda::CudaGraphExec>>,
    kernels: Qwen35Kernels,
    stream: CudaStream,
    decode_cache: Option<DecodeCache>,
    arena: DeviceBuffer,
    mlp_scales: Option<DeviceBuffer>,
    weights: Qwen35Weights,
    config: Qwen35Config,
    kv: DeviceBuffer,
    matrices: DeviceBuffer,
    histories: DeviceBuffer,
    workspace: DeviceBuffer,
    scores: DeviceBuffer,
    logits: Vec<f32>,
    sampleable_vocab: usize,
    position: usize,
    capacity: usize,
    // Physical stride in tokens, including temporary SoloSpec verification rows.
    kv_capacity: usize,
    valid: bool,
    draft: Option<Draft>,
    draft_active: bool,
    prefix: prefix::PrefixCache,
    tap: Tap,
    ctx: CudaContext,
}

impl Drop for Qwen35Engine {
    fn drop(&mut self) {
        // Interrupted appends can still have work in flight, and the engine
        // may have moved to another request thread since its last append.
        if self.ctx.set_current().is_ok() {
            let _ = self.stream.synchronize();
        }
    }
}

impl Qwen35Engine {
    pub fn load(
        dir: &Path,
        ctx: CudaContext,
        guard: &MemoryGuard,
        max_seq_len: usize,
    ) -> Result<Self, String> {
        Self::load_with_mtp_depth(dir, ctx, guard, max_seq_len, 0)
    }

    pub fn load_with_mtp(
        dir: &Path,
        ctx: CudaContext,
        guard: &MemoryGuard,
        max_seq_len: usize,
    ) -> Result<Self, String> {
        Self::load_with_mtp_depth(dir, ctx, guard, max_seq_len, 1)
    }

    pub fn load_with_mtp_depth(
        dir: &Path,
        ctx: CudaContext,
        guard: &MemoryGuard,
        max_seq_len: usize,
        depth: usize,
    ) -> Result<Self, String> {
        Self::load_configured(dir, ctx, guard, max_seq_len, depth, None)
    }
    pub fn load_with_dflash2(
        dir: &Path,
        ctx: CudaContext,
        guard: &MemoryGuard,
        max_seq_len: usize,
        drafter: &Path,
    ) -> Result<Self, String> {
        Self::load_configured(dir, ctx, guard, max_seq_len, 0, Some(Drafter::Flash(drafter)))
    }
    pub fn load_with_solospec(
        dir: &Path,
        ctx: CudaContext,
        guard: &MemoryGuard,
        max_seq_len: usize,
        pair: &Path,
    ) -> Result<Self, String> {
        Self::load_configured(dir, ctx, guard, max_seq_len, 0, Some(Drafter::Solo(pair)))
    }
    fn load_configured(
        dir: &Path,
        ctx: CudaContext,
        guard: &MemoryGuard,
        max_seq_len: usize,
        depth: usize,
        drafter: Option<Drafter<'_>>,
    ) -> Result<Self, String> {
        let config = Qwen35Config::from_file(dir.join("config.json"))?;
        let tokenizer = crate::tokenizer::BareTokenizer::from_dir(dir)?;
        let sampleable_vocab = tokenizer.contiguous_vocab_size(VOCAB)?;
        if sampleable_vocab <= 248_046 {
            return Err("Qwen35 tokenizer is missing required generation EOS IDs".into());
        }
        let archive = Qwen35Archive::open_dir(dir)?;
        let binding = Qwen35Binding::bind(&config, &archive)?;
        let chunk = PREFILL_CHUNK.min(max_seq_len);
        let (kv_capacity, mut plan) = if matches!(drafter, Some(Drafter::Solo(_))) {
            binding.estimate_solo(max_seq_len, chunk)?
        } else {
            (max_seq_len, binding.estimate(max_seq_len, chunk)?)
        };
        u32::try_from(kv_capacity).map_err(|_| "context exceeds CUDA position range")?;
        let draft = (depth != 0).then(|| MtpBinding::open(dir)).transpose()?;
        if let Some(binding) = &draft {
            binding.include_depth(&mut plan, max_seq_len, chunk, depth)?;
        }
        if let Some(Drafter::Flash(dir)) = drafter {
            Flash::budget(dir, &mut plan, max_seq_len, chunk, sampleable_vocab)?;
        }
        let pair = if let Some(Drafter::Solo(path)) = drafter {
            if tokenizer.encode("<|fim_pad|>", false)? != [solo::MASK] || sampleable_vocab <= solo::MASK as usize {
                return Err("SoloSpec requires the Qwen3.8 <|fim_pad|> token".into());
            }
            Some(solo::Pair::open(path, &binding, &mut plan)?)
        } else {
            None
        };
        let budget = plan.guarded_budget(guard)?;
        crate::startup::report(crate::startup::Event::Context(max_seq_len));
        crate::startup::step(crate::startup::Step::Weights);
        ctx.set_current().map_err(cuda)?;
        let alloc = |n: u64| DeviceBuffer::alloc(n as usize).map_err(cuda);
        let cache_bytes = if depth == 0 && drafter.is_none() {
            binding.decode_cache_bytes(&plan, &budget)
        } else {
            0
        };
        let arena = alloc(plan.weight_arena_bytes)?;
        {
            let mut staging = vec![0; binding.staging_bytes()];
            for entry in binding.tensors() {
                entry.upload(arena.as_device_ptr(), &mut staging)?;
            }
        }
        let kernels = Qwen35Kernels::load().map_err(cuda)?;
        let stream = CudaStream::new().map_err(cuda)?;
        let mut engine = Self {
            flash: None,
            flash_active: false,
            solo: None,
            solo_active: false,
            decode_graphs: (0..LAYERS).map(|_| Default::default()).collect(),
            mlp_scales: None,
            config,
            kv: alloc(plan.kv_bytes)?,
            matrices: alloc(plan.recurrent_bytes)?,
            histories: alloc(plan.conv_history_bytes)?,
            workspace: alloc(plan.scratch_bytes)?,
            scores: alloc(plan.logits_bytes)?,
            logits: vec![0.; plan.host_logits_bytes as usize / size_of::<f32>()],
            decode_cache: DecodeCache::build(cache_bytes, &binding, &arena, &kernels, &stream)
                .map_err(cuda)?,
            weights: binding.into_weights(),
            kernels,
            stream,
            arena,
            sampleable_vocab,
            position: 0,
            capacity: max_seq_len,
            kv_capacity,
            valid: false,
            draft: draft
                .map(|binding| {
                    crate::startup::step(crate::startup::Step::Mtp(depth));
                    Draft::load(binding, &plan, max_seq_len, chunk, depth)
                })
                .transpose()?,
            draft_active: depth != 0,
            prefix: prefix::PrefixCache::new(budget.hard_ceiling_bytes - plan.total_bytes),
            tap: Tap::default(),
            ctx,
        };
        drop(archive);
        if let Some(Drafter::Flash(dir)) = drafter {
            crate::startup::step(crate::startup::Step::Dflash);
            engine.flash = Some(Flash::load(&engine, dir, guard, chunk)?);
        }
        if let Some(pair) = pair {
            crate::startup::step(crate::startup::Step::SoloSpec);
            engine.solo = Some(pair.load(&engine)?);
        }
        // The full decode cache already includes an alternate MLP scale layout.
        if depth == 0 && drafter.is_none() && engine.decode_cache.is_none() {
            if let Some(bytes) = plan.decode_scale_bytes(&budget) {
                match DeviceBuffer::alloc(bytes) {
                    Ok(scales) => {
                        engine.mlp_scales = Some(scales);
                        engine.pack_mlp_scales().map_err(cuda)?;
                    }
                    Err(err) if err.code == CUDA_ERROR_OUT_OF_MEMORY => {}
                    Err(err) => return Err(cuda(err)),
                }
            }
        }
        engine.reset_caches()?;
        Ok(engine)
    }
    /// Leaves the rows of every decode pass in `tap`.
    pub fn set_xray(&mut self, tap: Tap) {
        self.tap = tap;
    }

    fn pack_mlp_scales(&self) -> Result<(), CudaError> {
        for (i, layer) in self.weights.layers.iter().enumerate() {
            if let (Mlp::Nvfp4(w), Some(dst)) = (&layer.mlp, self.layer_scales(i)) {
                unsafe { self.kernels.pack_mlp_scales(&self.stream, w.device(self), dst)? };
            }
        }
        Ok(())
    }

    fn layer_scales(&self, layer: usize) -> Option<MlpScales<'_>> {
        MlpScales::for_layer(self.mlp_scales.as_ref()?, layer)
    }
    pub(crate) fn dflash_stream(&self) -> &CudaStream {
        &self.stream
    }
    pub(crate) fn dflash_embedding(&self, token: u32, dst: u64) -> Result<(), CudaError> {
        copy_device_async(
            dst,
            self.ptr(self.weights.embed) + u64::from(token) * draft::ROW,
            HIDDEN * 2,
            &self.stream,
        )
    }
    pub(crate) fn dflash_project_head(
        &self,
        hidden: u64,
        rows: usize,
        out: u64,
    ) -> Result<(), String> {
        // The verifier reads its logits back before drafting the next block.
        // Use the idle padded score buffer to project all draft rows in one
        // pass over the shared vocabulary matrix, then compact the rows.
        if let Some(flash) = &self.flash {
            let bytes = VOCAB * size_of::<f32>();
            if rows > flash.scores.len_bytes() / bytes {
                return Err("draft head exceeds verifier score capacity".into());
            }
            unsafe {
                self.kernels.project_target(
                    &self.stream, Some(hidden), self.weights.lm_head.device(self), rows as u32,
                    HIDDEN as u32, VOCAB as u32, self.workspace.as_device_ptr(),
                    ProjectionOutput::LogitsF32(flash.scores.as_device_ptr()),
                )
            }
            .map_err(cuda)?;
            for row in 0..rows {
                copy_device_async(
                    out + (row * self.sampleable_vocab * 4) as u64,
                    flash.scores.as_device_ptr() + (row * bytes) as u64,
                    self.sampleable_vocab * 4, &self.stream,
                )
                .map_err(cuda)?;
            }
            return Ok(());
        }
        let chunk = Chunk::new(self, 1);
        for row in 0..rows {
            chunk
                .logits_from(
                    hidden + row as u64 * draft::ROW,
                    self.scores.as_device_ptr(),
                )
                .map_err(cuda)?;
            copy_device_async(
                out + (row * self.sampleable_vocab * 4) as u64,
                self.scores.as_device_ptr(),
                self.sampleable_vocab * 4,
                &self.stream,
            )
            .map_err(cuda)?;
        }
        Ok(())
    }
    fn ptr(&self, id: TensorId) -> u64 {
        self.arena.as_device_ptr() + id.offset()
    }

    fn decode_ptr(&self, id: TensorId) -> Option<u64> {
        self.decode_cache.as_ref()?.pointers[id.index]
    }

    /// Diagnostic entry point. Observe the last appended token's BF16 residual
    /// after each selected decoder layer. An observer error interrupts the append.
    pub fn prefill_observed(
        &mut self,
        tokens: &[u32],
        layers: &[usize],
        mut observe: impl FnMut(usize, &[f32]) -> Result<(), String>,
    ) -> Result<u32, String> {
        if !self.valid {
            return Err("Qwen35 sequence invalid; reset required".into());
        }
        if tokens.is_empty() || tokens.len() > self.capacity - self.position {
            return Err(format!(
                "cannot append {} tokens at {} with capacity {}",
                tokens.len(),
                self.position,
                self.capacity
            ));
        }
        if let Some(id) = tokens
            .iter()
            .find(|&&id| id as usize >= self.sampleable_vocab)
        {
            return Err(format!("invalid Qwen35 token ID {id}"));
        }
        if layers.iter().any(|&i| i >= LAYERS) {
            return Err("invalid observation layer".into());
        }
        self.ctx.set_current().map_err(cuda)?;
        // Partial enqueues, asynchronous faults and observer failures all require
        // resetting the entire hybrid state. Commit only after the logits transfer.
        self.valid = false;
        self.finish_flash_block()?;
        self.finish_solo_block()?;
        if let Some(d) = self.draft.as_mut() {
            d.pending.clear();
            d.prepared = None;
        }
        let mut pos = self.position;
        let end = pos + tokens.len();
        // Every DFlash2 layer reads context through a sliding window. There
        // is no draft query until this entire append finishes, and subsequent
        // queries move forward. Earlier target chunks still fill target KV
        // and advance the recurrent state normally.
        let first_draft_context = self.flash.as_ref()
            .filter(|_| self.flash_active)
            .map_or(end, |flash| flash.first_visible_context(end));
        for ids in tokens.chunks(PREFILL_CHUNK) {
            let chunk = Chunk::new(self, ids.len());
            chunk.target(
                ids,
                pos,
                false,
                if self.draft_active || !layers.is_empty() || ids.len() < 64 {
                    LastLayerRows::All
                } else if pos + ids.len() == end {
                    LastLayerRows::Last
                } else {
                    LastLayerRows::CacheOnly
                },
                if pos + ids.len() == end { layers } else { &[] },
                &mut observe,
            )?;
            if pos + ids.len() > first_draft_context {
                self.commit_flash_context(pos, ids.len())?;
            }
            if self.draft_active {
                let draft = self.draft.as_ref().unwrap();
                chunk
                    .norm(self.weights.final_norm, Some(chunk.branch))
                    .map_err(cuda)?;
                let first = draft.hidden.as_device_ptr() + draft::ROW;
                copy_device_async(first, chunk.normed, ids.len() * HIDDEN * 2, &self.stream)
                    .map_err(cuda)?;
                if pos + ids.len() == end {
                    chunk
                        .logits_from(
                            first + (ids.len() - 1) as u64 * draft::ROW,
                            self.scores.as_device_ptr(),
                        )
                        .map_err(cuda)?;
                }
                let skip = usize::from(pos == 0);
                if ids.len() > skip {
                    draft
                        .forward(
                            self,
                            &ids[skip..],
                            draft.hidden.as_device_ptr() + skip as u64 * draft::ROW,
                            pos.saturating_sub(1),
                            false,
                        )
                        .map_err(cuda)?;
                }
                copy_device_async(
                    draft.hidden.as_device_ptr(),
                    first + (ids.len() - 1) as u64 * draft::ROW,
                    HIDDEN * 2,
                    &self.stream,
                )
                .map_err(cuda)?;
            } else if pos + ids.len() == end {
                chunk.head().map_err(cuda)?;
            }
            pos += ids.len();
        }
        self.stream.synchronize().map_err(cuda)?;
        // SAFETY: all bit patterns are valid f32, the slice covers just this
        // vector's initialized storage, and the device copy is synchronous.
        let bytes = unsafe {
            std::slice::from_raw_parts_mut(
                self.logits.as_mut_ptr().cast::<u8>(),
                self.logits.len() * 4,
            )
        };
        copy_from_device_sync(bytes, self.scores.as_device_ptr()).map_err(cuda)?;
        if let Some(s) = &mut self.solo {
            s.history.extend_from_slice(tokens);
        }
        self.position = end;
        self.valid = true;
        Ok(sampleable_argmax(&self.logits, self.sampleable_vocab))
    }
}

/// Not a token. [`Qwen35Engine::settle`] appends it to the committed tokens when the DFlash2
/// ring ran ahead of them, so that [`Qwen35Engine::live_prefix`] keeps refusing the live state.
const RING_AHEAD: u32 = u32::MAX;

/// Rows of the loaded drafter that belong to a checkpoint.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum DraftRows {
    Mtp,
    Dflash2 { layers: usize, ring_rows: usize, row_bytes: usize },
}

/// Hooks for `v2_adapter`. The live state must be settled before its regions are read.
impl Qwen35Engine {
    /// Tokens whose state is committed and live. Empty during a request, after a failed one,
    /// and without prefix slots.
    pub fn resident(&self) -> &[u32] {
        if self.valid { self.prefix.tokens.get(..self.position).unwrap_or(&[]) } else { &[] }
    }

    /// Whether the loaded drafter holds state for every resident token. Sampled turns do not
    /// maintain it.
    pub(super) fn draft_is_live(&self) -> bool {
        let ring_ahead = self.prefix.tokens.len() != self.position;
        self.draft_active
            || (self.flash_active
                && !ring_ahead
                && self.flash.as_ref().is_some_and(|f| f.context_committed(self.position)))
    }

    /// `None` without a drafter that keeps state. SoloSpec only needs the token history.
    pub(super) fn draft_rows(&self) -> Option<DraftRows> {
        if self.draft.is_some() {
            return Some(DraftRows::Mtp);
        }
        let flash = self.flash.as_ref()?;
        let bytes = |pos| flash.context_regions(pos).first().map_or(0, |r| r.1);
        let row_bytes = bytes(1);
        Some(DraftRows::Dflash2 {
            layers: flash.context_regions(1).len() / 2,
            ring_rows: bytes(self.capacity).checked_div(row_bytes).unwrap_or(0),
            row_bytes,
        })
    }

    /// `(address, bytes)` of the drafter's state at `pos`: the MTP hidden row, K and V, or K and
    /// V of each DFlash2 ring.
    pub(super) fn draft_regions(&self, pos: usize) -> Vec<(u64, usize)> {
        if let Some(d) = &self.draft {
            // The MTP row of a token sits one position before the token.
            let row = KV_HEADS * HEAD_DIM;
            let kv = d.kv.as_device_ptr();
            let bytes = pos.saturating_sub(1) * row;
            return vec![
                (d.hidden.as_device_ptr(), draft::ROW as usize),
                (kv, bytes),
                (kv + (self.capacity * row) as u64, bytes),
            ];
        }
        self.flash.as_ref().map_or_else(Vec::new, |f| f.context_regions(pos))
    }

    /// Convolution history and recurrent matrices. MTP swaps these buffers between steps.
    pub(super) fn recurrent_regions(&self) -> [(u64, usize); 2] {
        [&self.histories, &self.matrices].map(|b| (b.as_device_ptr(), b.len_bytes()))
    }

    /// `(address, bytes)` of one K or V plane's rows `start..start + rows`.
    pub(super) fn kv_rows(&self, layer: usize, value: bool, start: usize, rows: usize) -> (u64, usize) {
        let row = KV_HEADS * HEAD_DIM;
        let plane = 2 * layer + usize::from(value);
        let offset = (plane * self.kv_capacity + start) * row;
        (self.kv.as_device_ptr() + offset as u64, rows * row)
    }

    pub(super) fn full_layers(&self) -> usize {
        let full = |l: &&Layer| matches!(l.attention, Attention::Full(_));
        self.weights.layers.iter().filter(full).count()
    }

    pub(super) fn cuda_ctx(&self) -> &CudaContext {
        &self.ctx
    }

    pub(super) fn cuda_stream(&self) -> &CudaStream {
        &self.stream
    }

    /// Bring recurrent state, KV and host logits to the committed position, as the last
    /// speculative block of a turn may extend beyond it.
    pub(super) fn settle(&mut self) -> Result<(), String> {
        self.ctx.set_current().map_err(cuda)?;
        if self.resident().is_empty() {
            return Ok(());
        }
        let ring_ahead = self.prefix.tokens.len() == self.position && !self.live_prefix();
        let logits = self.logits().to_vec();
        self.valid = false;
        self.logits.copy_from_slice(&logits);
        self.finish_solo_block()?;
        self.finish_flash_block()?;
        self.stream.synchronize().map_err(cuda)?;
        if ring_ahead {
            self.prefix.tokens.push(RING_AHEAD);
        }
        self.valid = true;
        Ok(())
    }

    /// Forget the live state and all prefix slots before a checkpoint overwrites them.
    pub(super) fn begin_restore(&mut self) {
        self.valid = false;
        self.position = 0;
        self.prefix.clear();
        self.clear_verifiers();
    }

    /// Publish restored device state as the committed conversation. `draft` says whether the
    /// drafter's state was restored too. Captured graphs hold addresses, not contents, so they
    /// stay usable.
    pub(super) fn adopt_restored(&mut self, tokens: &[u32], logits: &[u8], draft: bool) -> Result<(), String> {
        if tokens.is_empty() || tokens.len() > self.capacity {
            return Err(format!("cannot restore {} tokens with capacity {}", tokens.len(), self.capacity));
        }
        if let Some(id) = tokens.iter().find(|&&id| id as usize >= self.sampleable_vocab) {
            return Err(format!("invalid Qwen35 token ID {id}"));
        }
        let (values, rest) = logits.as_chunks::<4>();
        if values.len() != self.logits.len() || !rest.is_empty() {
            return Err("restored logits have the wrong size".into());
        }
        for (dst, &src) in self.logits.iter_mut().zip(values) {
            *dst = f32::from_le_bytes(src);
        }
        self.prefix.tokens.extend_from_slice(tokens);
        if let Some(s) = &mut self.solo {
            s.history.extend_from_slice(tokens);
        }
        self.solo_active = self.solo.is_some();
        self.draft_active = draft && self.draft.is_some();
        self.flash_active = draft && self.flash.is_some();
        self.position = tokens.len();
        self.valid = true;
        Ok(())
    }
}

impl BareModelEngine for Qwen35Engine {
    fn model_type(&self) -> &'static str {
        "qwen3_5"
    }
    fn eos_token_id(&self) -> u32 {
        248044
    }
    fn is_stop_token(&self, token: u32) -> bool {
        super::is_generation_eos(token)
    }
    fn vocab_size(&self) -> usize {
        self.sampleable_vocab
    }
    fn max_seq_len(&self) -> usize {
        self.capacity
    }
    fn pos(&self) -> usize {
        self.position
    }
    // This backend limits prompt plus emitted tokens to the selected context.
    fn remaining_output_tokens(&self) -> usize {
        self.capacity - self.position
    }
    fn reset_caches(&mut self) -> Result<(), String> {
        self.valid = false;
        self.prefix.clear();
        self.flash_active = self.flash.is_some();
        self.solo_active = self.solo.is_some();
        self.draft_active = self.draft.is_some();
        self.clear_verifiers();
        self.ctx.set_current().map_err(cuda)?;
        self.histories.memset_zero(&self.stream).map_err(cuda)?;
        self.matrices.memset_zero(&self.stream).map_err(cuda)?;
        // KV beyond the cursor is never read. Newly appended rows overwrite it.
        self.stream.synchronize().map_err(cuda)?;
        self.position = 0;
        self.valid = true;
        Ok(())
    }
    fn prefix_reuse_len(&self, prompt: &[u32]) -> usize {
        // The trait only supports appending to live state. begin_request
        // additionally handles rewinds and replay from saved logits.
        if self.live_prefix()
            && prompt.len() > self.position
            && prompt.starts_with(&self.prefix.tokens)
        {
            self.position
        } else {
            0
        }
    }
    fn prefill(&mut self, tokens: &[u32]) -> Result<u32, String> {
        self.prefill_observed(tokens, &[], |_, _| Ok(()))
    }
    fn decode_step(&mut self, token: u32) -> Result<u32, String> {
        self.tap.publish(|| Proposal::plain(token));
        self.prefill(&[token])
    }
    fn prepare_generation(&mut self, greedy: bool) {
        self.solo_active = greedy && self.solo.is_some();
        self.flash_active =
            self.flash.is_some() && greedy && (self.position == 0 || self.flash_active);
        // A live target-only prefix has no draft KV and cannot switch to MTP.
        self.draft_active =
            self.draft.is_some() && greedy && (self.position == 0 || self.draft_active);
    }
    fn greedy_step(&mut self, token: u32, remaining: usize) -> Result<u32, String> {
        if self.flash_active {
            self.flash_step(token, remaining)
        } else if self.solo_active {
            self.solo_step(token, remaining)
        } else {
            self.decode_greedy_step(token, remaining)
        }
    }
    fn logits(&self) -> &[f32] {
        if self.valid && self.position > 0 {
            self.flash.as_ref().and_then(|f| f.logits_at(self.position))
                .or_else(|| self.solo.as_ref()?.logits_at(self.position))
                .unwrap_or(&self.logits)
        } else {
            &[]
        }
    }
}

trait DeviceWeights {
    fn device(&self, engine: &Qwen35Engine) -> ProjectionWeights;
    fn for_rows(&self, engine: &Qwen35Engine, _rows: u32) -> ProjectionWeights {
        self.device(engine)
    }
}
impl Projections<Nvfp4> {
    fn device(&self, e: &Qwen35Engine) -> [ProjectionWeights; 3] {
        [self.gate.device(e), self.up.device(e), self.down.device(e)]
    }
}
impl DeviceWeights for Fp8 {
    fn for_rows(&self, e: &Qwen35Engine, rows: u32) -> ProjectionWeights {
        if rows == 1 {
            if let Some(weight) = e.decode_ptr(self.weight) {
                return ProjectionWeights::Fp8Decode { weight, channel_scale: e.ptr(self.channel_scale) };
            }
        }
        self.device(e)
    }
    fn device(&self, e: &Qwen35Engine) -> ProjectionWeights {
        ProjectionWeights::Fp8 {
            weight: e.ptr(self.weight),
            channel_scale: e.ptr(self.channel_scale),
        }
    }
}
impl DeviceWeights for Nvfp4 {
    fn for_rows(&self, e: &Qwen35Engine, rows: u32) -> ProjectionWeights {
        if rows == 1 {
            if let Some(block_scale) = e.decode_ptr(self.block_scale) {
                return ProjectionWeights::Nvfp4Decode {
                    packed: e.ptr(self.packed), block_scale,
                    input_global_scale: e.ptr(self.input_global_scale),
                    weight_global_scale: e.ptr(self.weight_global_scale),
                };
            }
        }
        self.device(e)
    }
    fn device(&self, e: &Qwen35Engine) -> ProjectionWeights {
        ProjectionWeights::Nvfp4 {
            packed: e.ptr(self.packed),
            block_scale: e.ptr(self.block_scale),
            input_global_scale: e.ptr(self.input_global_scale),
            weight_global_scale: e.ptr(self.weight_global_scale),
        }
    }
}

// Four BF16 hidden slabs and three FP32 intermediate slabs, exactly the
// binding estimate. Projected operands share the first intermediate slab;
// attention partials/quantized inputs share the remaining two in stream order.
#[derive(Clone, Copy, PartialEq)]
enum LastLayerRows {
    All,
    Last,
    CacheOnly,
}

struct Chunk<'a> {
    e: &'a Qwen35Engine,
    solo: Option<Pass>,
    rows: u32,
    residual: u64,
    branch: u64,
    normed: u64,
    operands: u64,
    scratch: u64,
}
impl<'a> Chunk<'a> {
    fn target(
        &self,
        ids: &[u32],
        pos: usize,
        checkpoint: bool,
        last_layer_rows: LastLayerRows,
        layers: &[usize],
        observe: &mut impl FnMut(usize, &[f32]) -> Result<(), String>,
    ) -> Result<(), String> {
        let e = self.e;
        let mut linear = 0;
        let mut full = 0;
        if ids.len() >= 64 {
            unsafe {
                e.kernels.embed_prompt(&e.stream, e.ptr(e.weights.embed), self.residual, ids)
            }.map_err(cuda)?;
        } else {
            for (row, &id) in ids.iter().enumerate() {
                copy_device_async(
                    self.residual + row as u64 * draft::ROW,
                    e.ptr(e.weights.embed) + u64::from(id) * draft::ROW,
                    HIDDEN * 2,
                    &e.stream,
                )
                .map_err(cuda)?;
            }
        }
        let graphs = if checkpoint || !layers.is_empty() || e.draft.is_some() {
            None
        } else if let Some(pass) = self.solo {
            Some(&e.solo.as_ref().unwrap().graphs[pass as usize])
        } else if self.rows == 1 {
            Some(&e.decode_graphs)
        } else if self.rows == 8 && e.flash_active {
            e.flash.as_ref().map(|f| &f.verify_graphs)
        } else {
            None
        };
        // Target decode can replay every position-independent run at once.
        // Start a new group at full attention, whose position changes each
        // step. Keep per-layer boundaries for observations and draft taps.
        let group_decode = graphs.is_some() && self.rows == 1 && e.flash.is_none() && e.solo.is_none();
        for group in e.weights.layers.chunk_by(|_, next| {
            group_decode && matches!(next.attention, Attention::Linear(_))
        }) {
            let i = full + linear;
            let layer = &group[0];
            let branch = (i != 0).then_some(self.branch);
            // Full attention takes the current position by value: enqueue that part eagerly.
            if let Attention::Full(w) = &layer.attention {
                self.norm(layer.input_norm, branch).map_err(cuda)?;
                let prune = i + 1 == e.weights.layers.len()
                    && last_layer_rows != LastLayerRows::All
                    && !(e.flash_active && e.flash.as_ref().unwrap().taps.contains(&i));
                self.full(w, full, pos, prune, i).map_err(cuda)?;
                if prune {
                    // Every layer's KV is now complete. Only the prompt's
                    // final query can reach the LM head; earlier rows have
                    // no remaining consumer in this target pass.
                    if last_layer_rows == LastLayerRows::Last {
                        let offset = u64::from(self.rows - 1) * draft::ROW;
                        let last = Self {
                            residual: self.residual + offset,
                            normed: self.normed + offset,
                            branch: self.branch + offset,
                            rows: 1,
                            ..*self
                        };
                        last.full(w, full, pos + self.rows as usize - 1, false, i).map_err(cuda)?;
                        match &layer.mlp {
                            Mlp::Fp8(w) => last.mlp(w, layer.post_attention_norm),
                            Mlp::Nvfp4(w) => last.mlp(w, layer.post_attention_norm),
                        }.map_err(cuda)?;
                    }
                    return Ok(());
                }
                full += 1;
            }
            let enqueue = || {
                let mut ordinal = linear;
                for (offset, layer) in group.iter().enumerate() {
                    let index = i + offset;
                    if let Attention::Linear(w) = &layer.attention {
                        self.norm(layer.input_norm, (index != 0).then_some(self.branch))?;
                        self.linear(w, ordinal, checkpoint, index)?;
                        ordinal += 1;
                    }
                    self.layer_mlp(layer, index)?;
                }
                Ok(())
            };
            if let Some(graphs) = graphs {
                let slot = &graphs[i];
                if slot.get().is_none() {
                    let graph =
                        bare_cuda::CudaGraphExec::capture(&e.stream, enqueue).map_err(cuda)?;
                    let _ = slot.set(graph);
                }
                slot.get().unwrap().launch(&e.stream).map_err(cuda)?;
            } else {
                enqueue().map_err(cuda)?;
            }
            linear = i + group.len() - full;
            if e.flash_active {
                let flash = e.flash.as_ref().unwrap();
                if let Some(slot) = flash.taps.iter().position(|&id| id == i) {
                    unsafe {
                        e.kernels.capture_feature(
                            &e.stream,
                            self.rows,
                            self.residual,
                            self.branch,
                            flash.features.as_device_ptr() + slot as u64 * draft::ROW,
                            (flash.taps.len() * HIDDEN) as u32,
                        )
                    }
                    .map_err(cuda)?;
                }
            }
            if layers.contains(&i) {
                observe(i, &self.last_residual().map_err(cuda)?)?;
            }
        }
        Ok(())
    }
    fn new(e: &'a Qwen35Engine, rows: usize) -> Self {
        let residual = e.workspace.as_device_ptr();
        let stride = (rows * HIDDEN * 2) as u64;
        let operands = residual + 4 * stride;
        Self {
            e,
            solo: None,
            rows: rows as u32,
            residual,
            branch: residual + stride,
            normed: residual + 2 * stride,
            operands,
            scratch: operands + (rows * INTERMEDIATE * 4) as u64,
        }
    }
    fn bf16_bytes(&self, width: usize) -> u64 {
        u64::from(self.rows) * (width * 2) as u64
    }
    fn norm(&self, weight: TensorId, branch: Option<u64>) -> Result<(), CudaError> {
        unsafe {
            self.e.kernels.hidden_norm(
                &self.e.stream,
                self.rows,
                self.residual,
                branch,
                self.e.ptr(weight),
                self.e.config.rms_norm_eps,
                self.normed,
            )
        }
    }
    fn project(
        &self,
        x: Option<u64>,
        w: &impl DeviceWeights,
        k: usize,
        n: usize,
        out: u64,
    ) -> Result<(), CudaError> {
        unsafe {
            self.e.kernels.project_target_tiled_scales(
                &self.e.stream,
                x,
                w.for_rows(self.e, self.rows),
                self.rows,
                k as u32,
                n as u32,
                self.scratch,
                ProjectionOutput::Bf16(out),
            )
        }
    }
    fn linear(
        &self,
        w: &LinearAttention,
        ordinal: usize,
        checkpoint: bool,
        layer: usize,
    ) -> Result<(), CudaError> {
        let e = self.e;
        let qkv = self.operands;
        let z = qkv + self.bf16_bytes(CONV_CHANNELS);
        let a = z + self.bf16_bytes(LINEAR_VALUES);
        let b = a + self.bf16_bytes(LINEAR_VALUE_HEADS);
        let gated = b + self.bf16_bytes(LINEAR_VALUE_HEADS);
        let gates = [e.ptr(w.a), e.ptr(w.b)];
        let joined = unsafe {
            e.kernels.try_linear_inputs(
                &e.stream, self.normed, [w.qkv.for_rows(e, self.rows), w.z.for_rows(e, self.rows)], gates,
                self.rows, self.scratch, qkv,
            )?
        };
        if !joined {
            self.project(Some(self.normed), &w.qkv, HIDDEN, CONV_CHANNELS, qkv)?;
            self.project(None, &w.z, HIDDEN, LINEAR_VALUES, z)?;
            unsafe {
                e.kernels.delta_ab(&e.stream, self.rows, self.normed, gates[0], gates[1], a, b)?;
            }
        }
        let state = DeltaState {
            matrix: e.matrices.as_device_ptr()
                + (ordinal * LINEAR_VALUES * LINEAR_KEY_DIM * 4) as u64,
            history: e.histories.as_device_ptr()
                + (ordinal * (CONV_TAPS - 1) * CONV_CHANNELS * 2) as u64,
        };
        let weights = DeltaWeights {
            conv: e.ptr(w.conv),
            a_log: e.ptr(w.a_log),
            dt_bias: e.ptr(w.dt_bias),
            norm: e.ptr(w.norm),
            eps: e.config.rms_norm_eps,
        };
        let quantized = self.rows >= 64;
        if let Some(pass) = self.solo {
            let s = e.solo.as_ref().unwrap();
            unsafe {
                e.kernels.solo_delta(
                    &e.stream,
                    DeltaInputs { qkv, z, a, b },
                    weights,
                    state,
                    s.delta(ordinal),
                    gated,
                    s.paths(pass),
                    s.recurrence_order(),
                )?;
            }
            self.project(Some(gated), &w.out, LINEAR_VALUES, HIDDEN, self.branch)?;
            return self.add_lora(layer, gated);
        }
        unsafe {
            e.kernels.delta_checkpoint(
                &e.stream,
                DeltaInputs { qkv, z, a, b },
                weights,
                state,
                self.rows,
                self.scratch,
                if quantized { DeltaOutput::Fp8InScratch { recurrent: gated } } else { DeltaOutput::Bf16(gated) },
                std::array::from_fn(|i| {
                    (checkpoint && i + 1 < self.rows as usize).then(|| {
                        let d = e.draft.as_ref().unwrap();
                        DeltaState {
                            matrix: d.states[i].0.as_device_ptr()
                                + (state.matrix - e.matrices.as_device_ptr()),
                            history: d.states[i].1.as_device_ptr()
                                + (state.history - e.histories.as_device_ptr()),
                        }
                    })
                }),
            )?;
        }
        self.project((!quantized).then_some(gated), &w.out, LINEAR_VALUES, HIDDEN, self.branch)
    }
    fn full(&self, w: &FullAttention, ordinal: usize, position: usize, cache_only: bool, layer: usize) -> Result<(), CudaError> {
        const Q: usize = QUERY_HEADS * HEAD_DIM;
        const KV: usize = KV_HEADS * HEAD_DIM;
        let e = self.e;
        let q = self.operands;
        let key = q + self.bf16_bytes(2 * Q);
        let value = key + self.bf16_bytes(KV);
        let gated = value + self.bf16_bytes(KV);
        let joined = !cache_only && unsafe {
            e.kernels.try_fp8_qkv(
                &e.stream, self.normed, [&w.q, &w.k, &w.v].map(|p| p.for_rows(e, self.rows)),
                self.rows, self.scratch, q,
            )?
        };
        if !joined {
            if !cache_only {
                self.project(Some(self.normed), &w.q, HIDDEN, 2 * Q, q)?;
            }
            self.project(cache_only.then_some(self.normed), &w.k, HIDDEN, KV, key)?;
            self.project(None, &w.v, HIDDEN, KV, value)?;
        }
        let plane = (e.kv_capacity * KV) as u64;
        let kc = e.kv.as_device_ptr() + 2 * ordinal as u64 * plane;
        let cache = AttentionCache {
            key: kc,
            value: kc + plane,
            k_scale: e.ptr(w.k_scale),
            v_scale: e.ptr(w.v_scale),
            capacity: e.kv_capacity as u32,
        };
        let norm = AttentionNorm {
            q_weight: e.ptr(w.q_norm),
            k_weight: e.ptr(w.k_norm),
            eps: e.config.rms_norm_eps,
            rope_theta: e.config.rope_theta,
        };
        if cache_only {
            return unsafe {
                e.kernels.append_kv(&e.stream, key, value, norm, cache, position as u32, self.rows)
            };
        }
        if let Some(pass) = self.solo {
            unsafe {
                e.kernels.solo_attention(&e.stream, q, key, value, norm, cache, position as u32,
                    self.scratch, gated, e.solo.as_ref().unwrap().paths(pass))?;
            }
            self.project(Some(gated), &w.o, Q, HIDDEN, self.branch)?;
            return self.add_lora(layer, gated);
        }
        // Smaller tiles limit the working set at short prefixes. For long
        // prefixes, amortize KV packing over the entire projection chunk.
        let tile = if position >= 16 * 1024 { PREFILL_CHUNK } else { 512 };
        for offset in (0..self.rows).step_by(tile) {
            let rows = (self.rows - offset).min(tile as u32);
            let bf16_offset = u64::from(offset) * 2;
            unsafe {
                e.kernels.full_attention(
                    &e.stream,
                    q + bf16_offset * (2 * Q) as u64,
                    key + bf16_offset * KV as u64,
                    value + bf16_offset * KV as u64,
                    norm,
                    cache,
                    position as u32 + offset,
                    rows,
                    self.scratch,
                    gated + bf16_offset * Q as u64,
                )?;
            }
        }
        self.project(Some(gated), &w.o, Q, HIDDEN, self.branch)
    }
    fn layer_mlp(&self, layer: &Layer, index: usize) -> Result<(), CudaError> {
        let norm = layer.post_attention_norm;
        match &layer.mlp {
            Mlp::Fp8(w) => self.mlp(w, norm),
            Mlp::Nvfp4(w) => {
                let (1, true, Some(scales)) = (self.rows, w.reuse_gate_input, self.e.layer_scales(index)) else {
                    return self.mlp(w, norm);
                };
                let input = GateUpInput::PostAttention {
                    residual: self.residual,
                    branch: self.branch,
                    weight: self.e.ptr(norm),
                    eps: self.e.config.rms_norm_eps,
                };
                unsafe {
                    self.e.kernels.decode_mlp(
                        &self.e.stream, input, w.device(self.e), scales, self.operands, self.scratch,
                    )
                }
            }
        }
    }
    fn mlp(&self, w: &Projections<impl DeviceWeights>, norm: TensorId) -> Result<(), CudaError> {
        let gate = self.operands;
        let down = w.down.device(self.e);
        let down_input = match down {
            ProjectionWeights::Nvfp4 {
                input_global_scale, ..
            } if TMA_PREFILL_ROWS.contains(&self.rows) => Some(input_global_scale),
            _ => None,
        };
        let fused = unsafe {
            self.e.kernels.try_nvfp4_gate_up(
                &self.e.stream,
                GateUpInput::PostAttention { residual: self.residual, branch: self.branch,
                    weight: self.e.ptr(norm), eps: self.e.config.rms_norm_eps },
                w.gate.for_rows(self.e, self.rows),
                w.up.for_rows(self.e, self.rows),
                w.reuse_gate_input,
                self.rows,
                self.scratch,
                down_input.map_or(GateUpOutput::Bf16(gate), |input_global|
                    GateUpOutput::Nvfp4 { scratch: gate, input_global }),
            )?
        };
        if fused {
            if down_input.is_some() {
                return unsafe {
                    self.e.kernels.project_target_tiled_scales(
                        &self.e.stream, None, down, self.rows, INTERMEDIATE as u32, HIDDEN as u32,
                        gate, ProjectionOutput::Bf16(self.branch),
                    )
                };
            }
            return self.project(Some(gate), &w.down, INTERMEDIATE, HIDDEN, self.branch);
        }
        self.norm(norm, Some(self.branch))?;
        let up = gate + self.bf16_bytes(INTERMEDIATE);
        self.project(Some(self.normed), &w.gate, HIDDEN, INTERMEDIATE, gate)?;
        self.project(
            (!w.reuse_gate_input).then_some(self.normed),
            &w.up,
            HIDDEN,
            INTERMEDIATE,
            up,
        )?;
        unsafe {
            self.e
                .kernels
                .swiglu(&self.e.stream, gate, up, self.rows * INTERMEDIATE as u32)?;
        }
        self.project(Some(gate), &w.down, INTERMEDIATE, HIDDEN, self.branch)
    }
    fn head(&self) -> Result<(), CudaError> {
        let e = self.e;
        let offset = (self.rows as u64 - 1) * (2 * HIDDEN) as u64;
        unsafe {
            e.kernels.hidden_norm(
                &e.stream,
                1,
                self.residual + offset,
                Some(self.branch + offset),
                e.ptr(e.weights.final_norm),
                e.config.rms_norm_eps,
                self.normed,
            )?;
        }
        self.logits_from(self.normed, e.scores.as_device_ptr())
    }
    fn logits_from(&self, hidden: u64, out: u64) -> Result<(), CudaError> {
        let e = self.e;
        unsafe {
            e.kernels.project_target(
                &e.stream,
                Some(hidden),
                e.weights.lm_head.for_rows(e, 1),
                1,
                HIDDEN as u32,
                VOCAB as u32,
                self.scratch,
                ProjectionOutput::LogitsF32(out),
            )
        }
    }
    fn last_residual(&self) -> Result<Vec<f32>, CudaError> {
        self.e.stream.synchronize()?;
        let row = |base| {
            let mut b = vec![0u8; 2 * HIDDEN];
            copy_from_device_sync(&mut b, base + self.bf16_bytes(HIDDEN) - (2 * HIDDEN) as u64)?;
            Ok::<_, CudaError>(b)
        };
        let branch = row(self.branch)?;
        let residual = row(self.residual)?;
        let widen = |b: [u8; 2]| f32::from_bits(u32::from(u16::from_le_bytes(b)) << 16);
        Ok(branch
            .as_chunks::<2>()
            .0
            .iter()
            .zip(residual.as_chunks::<2>().0)
            .map(|(&b, &r)| {
                let bits = (widen(b) + widen(r)).to_bits();
                f32::from_bits(bits.wrapping_add(0x7fff + ((bits >> 16) & 1)) & 0xffff0000)
            })
            .collect())
    }
}
