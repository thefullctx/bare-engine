use super::*;
use crate::dflash2::{DFlash2Config, DFlash2Engine, DraftTarget, DFLASH_UPLOAD_SLAB_BYTES};
use crate::SafetensorsArchive;
use bare_cuda::kernels::InklingKernels;

const BLOCK: usize = 8;

struct Verification {
    start: usize,
    inputs: Vec<u32>,
    verified_rows: usize,
    winners: [u32; BLOCK],
}

pub(super) struct Flash {
    // Per-layer executables capture the eight-row workspace, not a cursor or
    // token. Position-dependent full attention is enqueued outside each graph.
    pub(super) verify_graphs: Vec<std::sync::OnceLock<bare_cuda::CudaGraphExec>>,
    model: Option<DFlash2Engine>,
    dense: InklingKernels,
    pub(super) features: DeviceBuffer,
    pub(super) taps: Vec<usize>,
    matrices: DeviceBuffer,
    histories: DeviceBuffer,
    pub(super) scores: DeviceBuffer,
    block: Option<Verification>,
    proposed: usize,
    accepted: usize,
}

impl Flash {
    pub(super) fn context_regions(&self, pos: usize) -> Vec<(u64, usize)> {
        self.model.as_ref().unwrap().ssd_ctx_regions(pos, pos)
    }

    // Verification writes accepted rows to the ring eagerly. If generation
    // stopped mid-block those rows may have displaced still-visible history.
    pub(super) fn context_committed(&self, pos: usize) -> bool {
        self.block
            .as_ref()
            .is_none_or(|b| b.start + b.verified_rows == pos)
    }

    pub(super) fn first_visible_context(&self, position: usize) -> usize {
        let window = self.model.as_ref().unwrap().cfg.sliding_window;
        if window == 0 { 0 } else { position.saturating_sub(window) }
    }

    pub(super) fn budget(
        dir: &Path,
        plan: &mut MemoryEstimate,
        cap: usize,
        chunk: usize,
        sampleable_vocab: usize,
    ) -> Result<(), String> {
        let archive = SafetensorsArchive::open(dir.join("model.safetensors"))?;
        let cfg = DFlash2Config::from_dir(dir)?;
        cfg.validate_qwen(&archive)?;
        let arena = cfg.arena_sizes(&archive, cap, sampleable_vocab)?.0 as u64;
        let target_and_drafter = plan.total_bytes + arena;
        plan.upload_peak_bytes = plan
            .upload_peak_bytes
            .max(target_and_drafter + DFLASH_UPLOAD_SLAB_BYTES as u64);

        // After the upload slab drops, allocate the drafter's position, tree
        // and token buffers, then the verifier's features, scores and snapshots.
        let controls = aligned(4)? + aligned(24 * 4)? + aligned((BLOCK * 4) as u64)?;
        plan.total_bytes = target_and_drafter
            + controls
            + (chunk * cfg.target_layer_ids.len() * HIDDEN * 2 + BLOCK * VOCAB * 4) as u64
            + plan.recurrent_bytes
            + plan.conv_history_bytes;
        Ok(())
    }

    pub(super) fn load(
        e: &Qwen35Engine,
        dir: &Path,
        guard: &MemoryGuard,
        chunk: usize,
    ) -> Result<Self, String> {
        let dense = InklingKernels::load().map_err(cuda)?;
        let model =
            DFlash2Engine::load_target(dir, DraftTarget::Qwen(e, &dense), guard, e.capacity)?;
        let taps = model.cfg.target_layer_ids.clone();
        let alloc = |n| DeviceBuffer::alloc(n).map_err(cuda);
        let mut scores = DeviceBuffer::alloc_managed(BLOCK * VOCAB * 4).map_err(cuda)?;
        scores.memset_zero(&e.stream).map_err(cuda)?;
        Ok(Self {
            verify_graphs: (0..LAYERS).map(|_| Default::default()).collect(),
            features: alloc(chunk * taps.len() * HIDDEN * 2)?,
            taps,
            model: Some(model),
            dense,
            matrices: alloc(e.matrices.len_bytes())?,
            histories: alloc(e.histories.len_bytes())?,
            scores,
            block: None,
            proposed: 0,
            accepted: 0,
        })
    }

    pub(super) fn clear(&mut self) {
        self.block = None;
        self.proposed = 0;
        self.accepted = 0;
    }

    pub(super) fn logits_at(&self, position: usize) -> Option<&[f32]> {
        let block = self.block.as_ref()?;
        let index = position.checked_sub(block.start + 1)?;
        // A live block is published after all score writes finish. Subsequent
        // drafts discard the block before reusing its score buffer.
        (index < block.verified_rows).then(|| unsafe {
            &self.scores.as_host_slice::<f32>()[index * VOCAB..(index + 1) * VOCAB]
        })
    }
}

impl Qwen35Engine {
    pub fn dflash2_counts(&self) -> (usize, usize) {
        self.flash
            .as_ref()
            .map_or((0, 0), |f| (f.proposed, f.accepted))
    }

    pub(super) fn commit_flash_context(&self, pos: usize, count: usize) -> Result<(), String> {
        let f = self.flash.as_ref().unwrap();
        f.model.as_ref().unwrap().enqueue_target_context(
            DraftTarget::Qwen(self, &f.dense),
            f.features.as_device_ptr(),
            pos,
            count,
        )
    }

    /// Discard any unconsumed verification suffix before a new target append.
    /// KV beyond the cursor is overwritten; recurrent state needs exact replay.
    pub(super) fn finish_flash_block(&mut self) -> Result<(), String> {
        let Some(f) = &mut self.flash else {
            return Ok(());
        };
        let Some(block) = f.block.take() else {
            return Ok(());
        };
        let count = self.position - block.start;
        if count == block.inputs.len() {
            return Ok(());
        }
        copy_device_async(
            self.matrices.as_device_ptr(),
            f.matrices.as_device_ptr(),
            self.matrices.len_bytes(),
            &self.stream,
        )
        .map_err(cuda)?;
        copy_device_async(
            self.histories.as_device_ptr(),
            f.histories.as_device_ptr(),
            self.histories.len_bytes(),
            &self.stream,
        )
        .map_err(cuda)?;
        if count > 0 {
            Chunk::new(self, count).target(
                &block.inputs[..count],
                block.start,
                false,
                LastLayerRows::All,
                &[],
                &mut |_, _| Ok(()),
            )?;
        }
        Ok(())
    }

    pub(super) fn flash_step(&mut self, token: u32, remaining: usize) -> Result<u32, String> {
        if !self.valid
            || self.position == 0
            || self.position >= self.capacity
            || token as usize >= self.sampleable_vocab
        {
            return Err("invalid Qwen DFlash2 decode position or token".into());
        }
        if let Some(block) = &self.flash.as_ref().unwrap().block {
            let row = self.position - block.start;
            if row < block.verified_rows && block.inputs[row] == token {
                self.position += 1;
                return Ok(block.winners[row]);
            }
        }
        // Never verify across the attention kernel's change in split count.
        let boundary = if self.position < 256 {
            256 - self.position
        } else {
            usize::MAX
        };
        let rows = BLOCK
            .min(remaining)
            .min(boundary)
            .min(self.capacity - self.position);
        if rows < 2 {
            return self.decode_step(token);
        }
        self.ctx.set_current().map_err(cuda)?;
        self.valid = false;
        self.finish_flash_block()?;
        let mut model = self.flash.as_mut().unwrap().model.take().unwrap();
        let f = self.flash.as_ref().unwrap();
        // The trained block is always eight rows, even when the remaining
        // budget only allows verification of a prefix.
        let proposal = model.draft_target_block(
            DraftTarget::Qwen(self, &f.dense),
            token,
            self.position,
            BLOCK - 1,
        );
        self.flash.as_mut().unwrap().model = Some(model);
        let mut inputs = proposal?;
        inputs.truncate(rows);
        self.verify_flash_inputs(token, inputs, rows)
    }

    fn verify_flash_inputs(
        &mut self,
        token: u32,
        inputs: Vec<u32>,
        rows: usize,
    ) -> Result<u32, String> {
        if inputs.len() != rows
            || inputs[0] != token
            || inputs.iter().any(|&v| v as usize >= self.sampleable_vocab)
        {
            return Err("DFlash2 returned an invalid token block".into());
        }
        self.tap
            .publish(|| Proposal::chain(&inputs, Source::Dflash2));
        let f = self.flash.as_ref().unwrap();
        copy_device_async(
            f.matrices.as_device_ptr(),
            self.matrices.as_device_ptr(),
            self.matrices.len_bytes(),
            &self.stream,
        )
        .map_err(cuda)?;
        copy_device_async(
            f.histories.as_device_ptr(),
            self.histories.as_device_ptr(),
            self.histories.len_bytes(),
            &self.stream,
        )
        .map_err(cuda)?;
        let chunk = Chunk::new(self, rows);
        chunk.target(&inputs, self.position, false, LastLayerRows::All, &[], &mut |_, _| Ok(()))?;
        chunk
            .norm(self.weights.final_norm, Some(chunk.branch))
            .map_err(cuda)?;
        unsafe {
            self.kernels.project_target(
                &self.stream,
                Some(chunk.normed),
                self.weights.lm_head.device(self),
                rows as u32,
                HIDDEN as u32,
                VOCAB as u32,
                chunk.scratch,
                ProjectionOutput::LogitsF32(f.scores.as_device_ptr()),
            )
        }
        .map_err(cuda)?;
        f.dense.argmax_rows_strided(
            &self.stream, rows as u32, f.scores.as_device_ptr(), self.sampleable_vocab as i32,
            VOCAB as i32, chunk.scratch,
        ).map_err(cuda)?;
        self.stream.synchronize().map_err(cuda)?;
        let mut ids = [[0u8; 4]; BLOCK];
        copy_from_device_sync(ids[..rows].as_flattened_mut(), chunk.scratch).map_err(cuda)?;
        let winners = ids.map(u32::from_ne_bytes);
        let accepted = inputs[1..].iter().zip(&winners).take_while(|(a, b)| a == b).count();
        let f = self.flash.as_mut().unwrap();
        f.proposed += rows - 1;
        f.accepted += accepted;
        f.block = Some(Verification {
            start: self.position,
            inputs,
            verified_rows: 1 + accepted,
            winners,
        });
        self.commit_flash_context(self.position, 1 + accepted)?;
        self.stream.synchronize().map_err(cuda)?;
        self.position += 1;
        self.valid = true;
        Ok(winners[0])
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    #[test]
    #[ignore = "requires pinned Qwen target and DFlash2 checkpoints"]
    fn flash_upload_peak_includes_target_and_arena_but_precedes_verifier() {
        let target = PathBuf::from(std::env::var_os("BARE_QWEN35_MODEL").unwrap());
        let draft = PathBuf::from(std::env::var_os("BARE_QWEN35_DFLASH2").unwrap());
        let archive = Qwen35Archive::open_dir(&target).unwrap();
        let cfg = Qwen35Config::from_file(target.join("config.json")).unwrap();
        let cap = 320;
        let chunk = PREFILL_CHUNK.min(cap);
        let mut plan = Qwen35Binding::bind(&cfg, &archive)
            .unwrap()
            .estimate(cap, chunk)
            .unwrap();
        let target_bytes = plan.total_bytes;
        Flash::budget(&draft, &mut plan, cap, chunk, 248_077).unwrap();
        let archive = SafetensorsArchive::open(draft.join("model.safetensors")).unwrap();
        let arena = archive.file_size_bytes()
            + 5 * 2 * cap * 1024 * 2
            + 8 * 248_077 * 4
            + (48 << 20)
            + (archive.len() + 48) * 256;
        assert_eq!(
            plan.upload_peak_bytes,
            target_bytes + arena as u64 + (4 << 20)
        );
        assert_eq!(
            plan.total_bytes,
            target_bytes
                + arena as u64
                + 3 * 256
                + (chunk * 5 * HIDDEN * 2 + BLOCK * VOCAB * 4) as u64
                + plan.recurrent_bytes
                + plan.conv_history_bytes
        );
    }

    pub(super) fn load(flash: bool) -> Qwen35Engine {
        load_capacity(flash, 320.max(PREFILL_CHUNK + 1))
    }

    fn load_capacity(flash: bool, capacity: usize) -> Qwen35Engine {
        let dir = PathBuf::from(std::env::var_os("BARE_QWEN35_MODEL").unwrap());
        let ctx = CudaContext::primary(&bare_cuda::CudaDevice::get(0).unwrap()).unwrap();
        let guard = MemoryGuard::new(Default::default());
        if flash {
            Qwen35Engine::load_with_dflash2(
                &dir,
                ctx,
                &guard,
                capacity,
                &PathBuf::from(std::env::var_os("BARE_QWEN35_DFLASH2").unwrap()),
            )
            .unwrap()
        } else {
            Qwen35Engine::load(&dir, ctx, &guard, capacity).unwrap()
        }
    }

    #[test]
    #[ignore = "requires GB10 and pinned Qwen target"]
    fn drafter_capacity_must_match_target() {
        let e = load(false);
        let dense = InklingKernels::load().unwrap();
        let err = DFlash2Engine::load_target(
            Path::new("missing-checkpoint"),
            DraftTarget::Qwen(&e, &dense),
            &MemoryGuard::new(Default::default()),
            64,
        )
        .err()
        .unwrap();
        assert!(err.contains("capacity"), "{err}");
    }

    #[test]
    #[ignore = "requires GB10 and pinned Qwen target and DFlash2 checkpoints"]
    fn long_append_matches_incremental_draft_candidates_at_window_edge() {
        let rows = 2 * PREFILL_CHUNK + 128;
        let prompt: Vec<u32> = (0..rows).map(|i| (31 + i as u32 * 197) % 7001).collect();
        let mut engine = load_capacity(true, rows + 64 + BLOCK);
        let mut run = |batch| {
            engine.reset_caches().unwrap();
            let mut anchor = engine.prefill(&[42; 64]).unwrap();
            for ids in prompt.chunks(batch) {
                anchor = engine.prefill(ids).unwrap();
            }
            let position = engine.position;
            let mut model = engine.flash.as_mut().unwrap().model.take().unwrap();
            let flash = engine.flash.as_ref().unwrap();
            let path = model.draft_target_block(DraftTarget::Qwen(&engine, &flash.dense),
                                                anchor, position, BLOCK - 1).unwrap();
            let candidates = model.test_candidates();
            engine.flash.as_mut().unwrap().model = Some(model);
            (anchor, path, candidates)
        };
        // Run the pruned case first, before any omitted KV can have been
        // populated by a previous pass. Incremental appends commit all chunks.
        assert_eq!(run(rows), run(PREFILL_CHUNK));
    }

    #[test]
    #[ignore = "requires GB10 and pinned Qwen target and DFlash2 checkpoints"]
    fn flash_rejection_preserves_the_next_target_logits() {
        check_rejection_logits(&[42, 314, 26], &[0, 3, 6, 7]);
    }

    #[test]
    #[ignore = "requires GB10 and pinned Qwen target and DFlash2 checkpoints"]
    fn flash_prefix_settles_rejection_before_reporting_reuse() {
        let mut engine = load(true);
        engine.configure_prefix_cache(Some(1)).unwrap();
        let prompt = [42, 314, 26];
        let anchor = engine.prefill(&prompt).unwrap();
        let accepted = engine.decode_step(anchor).unwrap();
        let correction = engine.decode_step(accepted).unwrap();
        let expected = engine.decode_step(correction).unwrap();
        let logits = engine.logits().to_vec();
        let output = [anchor, accepted, correction];
        let next = [prompt, output].concat();

        for stop_before_correction in [false, true] {
            engine.reset_caches().unwrap();
            engine.prefill(&prompt).unwrap();
            engine.checkpoint().unwrap();
            let wrong = (correction + 1) % engine.vocab_size() as u32;
            let proposal = vec![anchor, accepted, wrong];
            assert_eq!(
                engine.verify_flash_inputs(anchor, proposal, 3).unwrap(),
                accepted
            );
            if !stop_before_correction {
                assert_eq!(engine.greedy_step(accepted, 1).unwrap(), correction);
            }
            let emitted = if stop_before_correction { 2 } else { 3 };
            engine.finish_request(&prompt, &output[..emitted]).unwrap();
            if !stop_before_correction {
                // Starting the next request must not replay counted target rows.
                assert!(engine.flash.as_ref().unwrap().block.is_none());
                assert_eq!(
                    sampleable_argmax(engine.logits(), engine.vocab_size()),
                    correction
                );
            }
            let cached = engine.begin_request(&next, true).unwrap();
            let consumed = if stop_before_correction { 0 } else { 2 };
            assert_eq!(cached, prompt.len() + consumed);
            assert_eq!(engine.prefill(&next[cached..]).unwrap(), expected);
            assert_eq!(engine.logits(), logits);
        }
    }

    #[test]
    #[ignore = "requires GB10 and pinned Qwen target and DFlash2 checkpoints"]
    fn long_flash_rejection_preserves_the_next_target_logits() {
        let prompt = vec![42; 32 * 1024 + 1];
        check_rejection_logits(&prompt, &[3]);
    }

    fn check_rejection_logits(prompt: &[u32], accept_counts: &[usize]) {
        let capacity = prompt.len() + 16;
        let mut serial = load_capacity(false, capacity);
        let anchor = serial.prefill(prompt).unwrap();
        let mut ids = vec![anchor];
        let mut distributions = Vec::new();
        for _ in 0..9 {
            ids.push(serial.decode_step(*ids.last().unwrap()).unwrap());
            distributions.push(serial.logits().to_vec());
        }
        drop(serial);
        let mut spec = load_capacity(true, capacity);
        for &accepted in accept_counts {
            spec.reset_caches().unwrap();
            assert_eq!(spec.prefill(prompt).unwrap(), anchor);
            let mut candidates = ids[..8].to_vec();
            if accepted < 7 {
                candidates[1 + accepted] = (candidates[1 + accepted] + 1) % 248000;
            }
            assert_eq!(
                spec.verify_flash_inputs(anchor, candidates, 8).unwrap(),
                ids[1]
            );
            assert_eq!(spec.dflash2_counts(), (7, accepted));
            for i in 1..=accepted {
                assert_eq!(spec.greedy_step(ids[i], 1).unwrap(), ids[i + 1]);
            }
            assert_eq!(spec.logits(), distributions[accepted]);
            assert_eq!(
                spec.decode_step(ids[accepted + 1]).unwrap(),
                ids[accepted + 2]
            );
            assert_eq!(spec.logits(), distributions[accepted + 1]);
        }
    }

    #[test]
    #[ignore = "requires GB10 and pinned Qwen target and DFlash2 checkpoints"]
    fn flash_generation_honors_eos_and_token_budget() {
        // Thinking-off planet prompt and continuations from the frozen target manifest.
        let mut prompt = vec![
            248045, 846, 198, 657, 799, 11247, 303, 279, 12570, 1785, 13, 248046, 198, 248045,
            74455, 198, 248068, 271, 248069, 271,
        ];
        let mut engine = load(true);
        for (budget, expected) in [
            (1, &[44][..]),
            (8, &[44, 1506, 248046]),
            (8, &[198, 248044]),
        ] {
            engine.reset_caches().unwrap();
            let generated = crate::generate_stream(
                &mut engine,
                &prompt,
                budget,
                &Default::default(),
                &mut |_| true,
            )
            .unwrap();
            assert_eq!(generated.token_ids, expected);
            assert_eq!(engine.pos(), prompt.len() + expected.len() - 1);
            assert_eq!(engine.dflash2_counts().0 == 0, budget == 1);
            if expected.last() == Some(&248046) {
                prompt.extend_from_slice(expected);
            }
        }
    }

    #[test]
    #[ignore = "requires GB10 and pinned Qwen target and DFlash2 checkpoints"]
    fn flash_context_features_match_target_layer_outputs() {
        let mut serial = load(false);
        let mut spec = load(true);
        let taps = spec.flash.as_ref().unwrap().taps.clone();
        let ids: Vec<_> = [42, 314, 26]
            .into_iter()
            .cycle()
            .take(PREFILL_CHUNK + 1)
            .collect();
        for chunk in ids.chunks(PREFILL_CHUNK) {
            let tok = spec.prefill(chunk).unwrap();
            let mut bytes = vec![0; chunk.len() * HIDDEN * taps.len() * 2];
            copy_from_device_sync(
                &mut bytes,
                spec.flash.as_ref().unwrap().features.as_device_ptr(),
            )
            .unwrap();
            // Compare the boundary rows through the independent diagnostic observer.
            if chunk.len() > 1 {
                serial.prefill(&chunk[..chunk.len() - 1]).unwrap();
            }
            let last = &chunk[chunk.len() - 1..];
            let predicted = serial
                .prefill_observed(last, &taps, |layer, values| {
                    let slot = taps.iter().position(|&i| i == layer).unwrap();
                    let start = ((chunk.len() - 1) * taps.len() + slot) * HIDDEN * 2;
                    for (v, b) in values
                        .iter()
                        .zip(bytes[start..start + HIDDEN * 2].as_chunks::<2>().0)
                    {
                        assert_eq!(v.to_bits() >> 16, u32::from(u16::from_le_bytes(*b)));
                    }
                    Ok(())
                })
                .unwrap();
            assert_eq!(predicted, tok);
        }
    }
}
#[cfg(test)]
#[test]
#[ignore = "requires GB10 and pinned Qwen target and DFlash2 checkpoints"]
fn flash_drafter_reference() {
    let mut e = tests::load(true);
    let prompt = [42, 314, 26];
    let anchor = e.prefill(&prompt).unwrap();
    let mut model = e.flash.as_mut().unwrap().model.take().unwrap();
    let f = e.flash.as_ref().unwrap();
    let path = model
        .draft_target_block(DraftTarget::Qwen(&e, &f.dense), anchor, prompt.len(), 7)
        .unwrap();
    let ids = model.test_candidates();
    let reference: serde_json::Value =
        serde_json::from_str(include_str!("../fixtures/dflash2-proposal.json")).unwrap();
    assert_eq!(serde_json::json!(path), reference["path"]);
    // BF16 convolutions and the output head have different reduction and
    // rounding orders in PyTorch. Compare the candidate sets as well as the
    // exact selected path so a weak or inactive drafter cannot pass on parity.
    for (row, want) in ids
        .as_chunks::<16>()
        .0
        .iter()
        .zip(reference["candidates"].as_array().unwrap())
    {
        let overlap = want
            .as_array()
            .unwrap()
            .iter()
            .filter(|v| row.contains(&(v.as_i64().unwrap() as i32)))
            .count();
        assert!(overlap >= 15, "only {overlap}/16 candidates matched");
    }
}
