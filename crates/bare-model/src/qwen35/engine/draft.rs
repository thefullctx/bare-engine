use super::*;
use crate::qwen35::mtp::MtpOffsets;
use bare_cuda::kernels::InklingKernels;
use std::collections::VecDeque;

pub(super) const ROW: u64 = (HIDDEN * 2) as u64;
const Q: usize = QUERY_HEADS * HEAD_DIM;
const KV: usize = KV_HEADS * HEAD_DIM;

pub(super) struct Draft {
    arena: DeviceBuffer,
    offsets: MtpOffsets,
    dense: InklingKernels,
    pub(super) kv: DeviceBuffer,
    scale: DeviceBuffer,
    pub(super) hidden: DeviceBuffer,
    scores: DeviceBuffer,
    host: Vec<f32>,
    pub(super) states: Vec<(DeviceBuffer, DeviceBuffer)>,
    pub(super) pending: VecDeque<VerifiedRow>,
    pub(super) prepared: Option<(usize, u32)>,
    pub(super) proposed: [usize; MAX_MTP_DEPTH],
    pub(super) accepted: [usize; MAX_MTP_DEPTH],
}

pub(super) struct VerifiedRow {
    input: u32,
    row: usize,
    state_slot: usize,
}

impl Draft {
    pub(super) fn load(
        binding: MtpBinding,
        plan: &MemoryEstimate,
        cap: usize,
        chunk: usize,
        depth: usize,
    ) -> Result<Self, String> {
        let alloc = |bytes| DeviceBuffer::alloc(bytes).map_err(cuda);
        let arena = alloc(binding.arena_bytes() as usize)?;
        for (name, offset) in &binding.tensors {
            copy_to_device_sync(
                arena.as_device_ptr() + offset,
                binding.archive.get(name)?.data,
            )
            .map_err(cuda)?;
        }
        let scale = alloc(2)?;
        copy_to_device_sync(scale.as_device_ptr(), &0x3f80u16.to_le_bytes()).map_err(cuda)?;
        Ok(Self {
            arena,
            offsets: binding.offsets,
            dense: InklingKernels::load().map_err(cuda)?,
            kv: alloc(cap * KV * 2)?,
            scale,
            hidden: alloc((chunk + 2) * ROW as usize)?,
            scores: alloc(depth * VOCAB * 4)?,
            host: vec![0.; VOCAB],
            states: (0..depth)
                .map(|_| {
                    Ok::<_, String>((
                        alloc(plan.recurrent_bytes as usize)?,
                        alloc(plan.conv_history_bytes as usize)?,
                    ))
                })
                .collect::<Result<_, _>>()?,
            pending: VecDeque::with_capacity(depth),
            prepared: None,
            proposed: [0; MAX_MTP_DEPTH],
            accepted: [0; MAX_MTP_DEPTH],
        })
    }

    /// Hidden at target position i pairs with the embedding of token i+1.
    /// History-only rows stop as soon as their rotated K and V are cached.
    pub(super) fn forward(
        &self,
        e: &Qwen35Engine,
        ids: &[u32],
        hidden: u64,
        position: usize,
        predict: bool,
    ) -> Result<(), CudaError> {
        let c = Chunk::new(e, ids.len());
        let w = self.offsets;
        let base = self.arena.as_device_ptr();
        let norm = |rows, x, branch, weight, y| unsafe {
            e.kernels.hidden_norm(
                &e.stream,
                rows,
                x,
                branch,
                base + weight,
                e.config.rms_norm_eps,
                y,
            )
        };
        let project = |x, weight, k, n, y| {
            self.dense.linear_bf16_batched(
                &e.stream,
                x,
                base + weight,
                c.rows as i32,
                k as i32,
                n as i32,
                y,
            )
        };
        // Concatenation is row-major [embedding, hidden], not two slabs.
        for (i, &id) in ids.iter().enumerate() {
            let row = i as u64;
            norm(
                1,
                e.ptr(e.weights.embed) + u64::from(id) * ROW,
                None,
                w.embed_norm,
                c.operands + 2 * row * ROW,
            )?;
            norm(
                1,
                hidden + row * ROW,
                None,
                w.hidden_norm,
                c.operands + (2 * row + 1) * ROW,
            )?;
        }
        project(c.operands, w.fc, 2 * HIDDEN, HIDDEN, c.residual)?;
        norm(c.rows, c.residual, None, w.input_norm, c.normed)?;
        let q = c.operands;
        let k = q + c.bf16_bytes(2 * Q);
        let v = k + c.bf16_bytes(KV);
        let gated = v + c.bf16_bytes(KV);
        project(c.normed, w.k, HIDDEN, KV, k)?;
        project(c.normed, w.v, HIDDEN, KV, v)?;
        let norms = AttentionNorm {
            q_weight: base + w.q_norm,
            k_weight: base + w.k_norm,
            eps: e.config.rms_norm_eps,
            rope_theta: e.config.rope_theta,
        };
        let cache = AttentionCache {
            key: self.kv.as_device_ptr(),
            value: self.kv.as_device_ptr() + (e.capacity * KV) as u64,
            k_scale: self.scale.as_device_ptr(),
            v_scale: self.scale.as_device_ptr(),
            capacity: e.capacity as u32,
        };
        if !predict {
            return unsafe {
                e.kernels
                    .append_kv(&e.stream, k, v, norms, cache, position as u32, c.rows)
            };
        }
        project(c.normed, w.q, HIDDEN, 2 * Q, q)?;
        unsafe {
            e.kernels.full_attention(
                &e.stream,
                q,
                k,
                v,
                norms,
                cache,
                position as u32,
                c.rows,
                c.scratch,
                gated,
            )?;
        }
        project(gated, w.o, Q, HIDDEN, c.branch)?;
        norm(c.rows, c.residual, Some(c.branch), w.post_norm, c.normed)?;
        let gate = c.operands;
        let up = gate + c.bf16_bytes(INTERMEDIATE);
        project(c.normed, w.gate, HIDDEN, INTERMEDIATE, gate)?;
        project(c.normed, w.up, HIDDEN, INTERMEDIATE, up)?;
        unsafe {
            e.kernels
                .swiglu(&e.stream, gate, up, c.rows * INTERMEDIATE as u32)?;
        }
        project(gate, w.down, INTERMEDIATE, HIDDEN, c.branch)?;
        norm(c.rows, c.residual, Some(c.branch), w.norm, c.normed)?;
        c.logits_from(c.normed, self.scores.as_device_ptr())
    }
}

pub(super) fn read_scores(device: u64, scores: &mut [f32]) -> Result<(), CudaError> {
    // All bit patterns are valid f32 and we overwrite the whole initialized row.
    let bytes = unsafe {
        std::slice::from_raw_parts_mut(
            scores.as_mut_ptr().cast::<u8>(),
            std::mem::size_of_val(scores),
        )
    };
    copy_from_device_sync(bytes, device)
}

impl Qwen35Engine {
    pub fn mtp_counts(&self) -> (usize, usize) {
        self.draft.as_ref().map_or((0, 0), |d| {
            (d.proposed.iter().sum(), d.accepted.iter().sum())
        })
    }

    pub fn mtp_counts_by_position(&self) -> Vec<(usize, usize)> {
        self.draft.as_ref().map_or_else(Vec::new, |d| {
            (0..d.states.len())
                .map(|i| (d.proposed[i], d.accepted[i]))
                .collect()
        })
    }

    /// Return the verified first choice. If accepted, save the second row in
    /// shadow buffers: EOS/cancellation can stop after the first callback.
    pub fn verify_pair(&mut self, current: u32, draft_id: u32) -> Result<u32, String> {
        self.verify_chain(current, &[draft_id])
    }

    fn verify_chain(&mut self, current: u32, drafts: &[u32]) -> Result<u32, String> {
        let rows = drafts.len() + 1;
        if !self.valid
            || !self.draft_active
            || self.position == 0
            || drafts.is_empty()
            || drafts.len() > self.draft.as_ref().unwrap().states.len()
            || (self.position < 256 && self.position + rows > 256)
            || self.capacity - self.position < rows
            || std::iter::once(&current)
                .chain(drafts)
                .any(|&v| v as usize >= self.sampleable_vocab)
        {
            return Err("invalid MTP chain length, token ID, or verification range".into());
        }
        self.ctx.set_current().map_err(cuda)?;
        self.valid = false;
        let d = self.draft.as_ref().unwrap();
        // The public forced-verification path may not have called propose.
        // Refresh this slot when the proposal did not already fill it.
        if d.prepared != Some((self.position, current)) {
            d.forward(
                self,
                &[current],
                d.hidden.as_device_ptr(),
                self.position - 1,
                false,
            )
            .map_err(cuda)?;
        }
        let inputs: Vec<_> = std::iter::once(current)
            .chain(drafts.iter().copied())
            .collect();
        self.tap.publish(|| Proposal::chain(&inputs, Source::Mtp));
        let chunk = Chunk::new(self, rows);
        chunk.target(&inputs, self.position, true, LastLayerRows::All, &[], &mut |_, _| Ok(()))?;
        chunk
            .norm(self.weights.final_norm, Some(chunk.branch))
            .map_err(cuda)?;
        let hidden = d.hidden.as_device_ptr();
        copy_device_async(hidden, chunk.normed, rows * ROW as usize, &self.stream).map_err(cuda)?;
        chunk
            .logits_from(hidden, self.scores.as_device_ptr())
            .map_err(cuda)?;
        for i in 1..rows {
            chunk
                .logits_from(
                    hidden + i as u64 * ROW,
                    d.scores.as_device_ptr() + ((i - 1) * VOCAB * 4) as u64,
                )
                .map_err(cuda)?;
        }
        self.stream.synchronize().map_err(cuda)?;
        read_scores(self.scores.as_device_ptr(), &mut self.logits).map_err(cuda)?;
        let first = sampleable_argmax(&self.logits, self.sampleable_vocab);
        let d = self.draft.as_mut().unwrap();
        // The live buffers now hold the final row; swap in the first
        // checkpoint. Slot zero henceforth holds the final speculative state.
        std::mem::swap(&mut self.matrices, &mut d.states[0].0);
        std::mem::swap(&mut self.histories, &mut d.states[0].1);
        d.pending.clear();
        let mut winner = first;
        for (i, &id) in drafts.iter().enumerate() {
            d.proposed[i] += 1;
            if id != winner {
                break;
            }
            d.accepted[i] += 1;
            let row = i + 1;
            d.pending.push_back(VerifiedRow {
                input: id,
                row,
                state_slot: if row == drafts.len() { 0 } else { row },
            });
            if row < drafts.len() {
                read_scores(
                    d.scores.as_device_ptr() + (i * VOCAB * 4) as u64,
                    &mut d.host,
                )
                .map_err(cuda)?;
                winner = sampleable_argmax(&d.host, self.sampleable_vocab);
            }
        }
        d.prepared = None;
        self.position += 1;
        self.valid = true;
        Ok(first)
    }

    pub fn decode_greedy_step(&mut self, token: u32, remaining: usize) -> Result<u32, String> {
        if !self.valid {
            return Err("Qwen35 sequence invalid; reset required".into());
        }
        if self.draft_active
            && self
                .draft
                .as_ref()
                .unwrap()
                .pending
                .front()
                .is_some_and(|p| p.input == token)
        {
            self.ctx.set_current().map_err(cuda)?;
            self.valid = false;
            let d = self.draft.as_ref().unwrap();
            let hidden = d.hidden.as_device_ptr();
            d.forward(self, &[token], hidden, self.position - 1, false)
                .map_err(cuda)?;
            let row = d.pending.front().unwrap().row;
            copy_device_async(
                hidden,
                hidden + row as u64 * ROW,
                ROW as usize,
                &self.stream,
            )
            .map_err(cuda)?;
            self.stream.synchronize().map_err(cuda)?;
            let d = self.draft.as_mut().unwrap();
            read_scores(
                d.scores.as_device_ptr() + ((row - 1) * VOCAB * 4) as u64,
                &mut self.logits,
            )
            .map_err(cuda)?;
            let slot = d.pending.pop_front().unwrap().state_slot;
            std::mem::swap(&mut self.matrices, &mut d.states[slot].0);
            std::mem::swap(&mut self.histories, &mut d.states[slot].1);
            self.position += 1;
            self.valid = true;
            return Ok(sampleable_argmax(&self.logits, self.sampleable_vocab));
        }
        // The target attention kernel changes its split count at 256. Avoid
        // applying the later row's reduction order to the earlier one.
        if !self.draft_active
            || remaining < 2
            || self.capacity - self.position < 2
            || self.position == 255
        {
            return self.decode_step(token);
        }
        let boundary = if self.position < 256 {
            256 - self.position
        } else {
            usize::MAX
        };
        let depth = self
            .draft
            .as_ref()
            .unwrap()
            .states
            .len()
            .min(remaining - 1)
            .min(self.capacity - self.position - 1)
            .min(boundary - 1);
        let mut drafts = vec![self.propose(token)?];
        for i in 1..depth {
            self.valid = false;
            let d = self.draft.as_ref().unwrap();
            // Same MTP head recurs on its previous (normalized) output and
            // the next proposed embedding. Committed target hiddens replace
            // these speculative KV rows as the accepted prefix is consumed.
            d.forward(
                self,
                &[drafts[i - 1]],
                Chunk::new(self, 1).normed,
                self.position - 1 + i,
                true,
            )
            .map_err(cuda)?;
            self.stream.synchronize().map_err(cuda)?;
            let d = self.draft.as_mut().unwrap();
            read_scores(d.scores.as_device_ptr(), &mut d.host).map_err(cuda)?;
            drafts.push(sampleable_argmax(&d.host, self.sampleable_vocab));
            self.valid = true;
        }
        self.verify_chain(token, &drafts)
    }

    pub fn propose(&mut self, current: u32) -> Result<u32, String> {
        if !self.valid
            || !self.draft_active
            || self.position == 0
            || current as usize >= self.sampleable_vocab
        {
            return Err("MTP proposal needs a live greedy prefix and a valid token".into());
        }
        self.ctx.set_current().map_err(cuda)?;
        self.valid = false;
        let draft = self.draft.as_ref().unwrap();
        draft
            .forward(
                self,
                &[current],
                draft.hidden.as_device_ptr(),
                self.position - 1,
                true,
            )
            .map_err(cuda)?;
        self.stream.synchronize().map_err(cuda)?;
        let draft = self.draft.as_mut().unwrap();
        read_scores(draft.scores.as_device_ptr(), &mut draft.host).map_err(cuda)?;
        draft.prepared = Some((self.position, current));
        draft.pending.clear();
        self.valid = true;
        Ok(sampleable_argmax(&draft.host, self.sampleable_vocab))
    }
}

#[cfg(test)]
#[test]
#[ignore = "requires GB10 and pinned Qwen checkpoint"]
fn three_drafts_commit_only_matching_prefix() {
    let dir = std::path::PathBuf::from(std::env::var("BARE_QWEN35_MODEL").unwrap());
    let dev = bare_cuda::CudaDevice::get(0).unwrap();
    let load = |depth| {
        Qwen35Engine::load_with_mtp_depth(
            &dir,
            CudaContext::primary(&dev).unwrap(),
            &MemoryGuard::new(Default::default()),
            96,
            depth,
        )
        .unwrap()
    };
    let mut serial = load(0);
    let mut speculative = load(3);
    for accepted in 0..=3 {
        serial.reset_caches().unwrap();
        speculative.reset_caches().unwrap();
        let current = serial.prefill(&[42, 314, 26]).unwrap();
        assert_eq!(speculative.prefill(&[42, 314, 26]).unwrap(), current);
        let mut choices = Vec::new();
        let mut logits = Vec::new();
        let mut next = current;
        for _ in 0..5 {
            next = serial.decode_step(next).unwrap();
            choices.push(next);
            logits.push(serial.logits().to_vec());
        }
        let mut drafts = choices[..3].to_vec();
        if accepted < 3 {
            drafts[accepted] = (drafts[accepted] + 1) % 248077;
        }
        let first = speculative.verify_chain(current, &drafts).unwrap();
        assert_eq!(first, choices[0]);
        assert_eq!(speculative.logits(), logits[0]);
        for i in 0..accepted {
            assert_eq!(
                speculative.greedy_step(choices[i], 1).unwrap(),
                choices[i + 1]
            );
            assert_eq!(speculative.logits(), logits[i + 1]);
        }
        assert_eq!(speculative.pos(), 4 + accepted);
        assert_eq!(
            speculative.decode_step(choices[accepted]).unwrap(),
            choices[accepted + 1]
        );
        assert_eq!(speculative.logits(), logits[accepted + 1]);
    }
}

#[cfg(test)]
#[test]
#[ignore = "requires GB10 and pinned Qwen checkpoint"]
fn native_draft_matches_reference() {
    let dir = std::path::PathBuf::from(std::env::var("BARE_QWEN35_MODEL").unwrap());
    let device = bare_cuda::CudaDevice::get(0).unwrap();
    let mut engine = Qwen35Engine::load_with_mtp(
        &dir,
        CudaContext::primary(&device).unwrap(),
        &MemoryGuard::new(Default::default()),
        96,
    )
    .unwrap();
    let capture: serde_json::Value = serde_json::from_slice(
        &std::fs::read(std::env::var("BARE_QWEN35_MTP_REFERENCE").unwrap()).unwrap(),
    )
    .unwrap();
    let cases = capture.as_array().unwrap();
    assert_eq!(cases.len(), 2);
    for (case, expected_prompt) in cases.iter().zip([
        vec![42],
        [42, 314, 26].into_iter().cycle().take(65).collect(),
    ]) {
        let ids: Vec<u32> = serde_json::from_value(case["prompt"].clone()).unwrap();
        assert_eq!(ids, expected_prompt);
        assert_eq!(case["steps"].as_array().unwrap().len(), 4);
        engine.reset_caches().unwrap();
        engine.prefill(&ids).unwrap();
        for (i, pair) in case["steps"].as_array().unwrap().iter().enumerate() {
            let token = pair[0].as_u64().unwrap() as u32;
            assert_eq!(token, [198, 12, 42, 314][i]);
            assert_eq!(
                case["rows"][i]["position"].as_u64().unwrap() as usize,
                engine.pos() - 1
            );
            let draft = engine.propose(token).unwrap();
            assert_eq!(u64::from(draft), pair[1].as_u64().unwrap());
            // vLLM prefills each forced prefix as a batch; BARE extends a serial
            // trajectory. Compare directions as well as top-1 to catch a wrong
            // hidden tap without assuming the two reductions are bit-identical.
            let hidden = engine.draft.as_ref().unwrap().hidden.as_device_ptr();
            for (name, ptr) in [
                ("input_hidden", hidden),
                ("draft_hidden", Chunk::new(&engine, 1).normed),
            ] {
                let mut bytes = [0u8; 32];
                copy_from_device_sync(&mut bytes, ptr).unwrap();
                let actual: Vec<_> = bytes
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|p| {
                        f32::from_bits(u32::from(u16::from_le_bytes([p[0], p[1]])) << 16) as f64
                    })
                    .collect();
                let reference: Vec<f64> =
                    serde_json::from_value(case["rows"][i][name].clone()).unwrap();
                assert_eq!(reference.len(), 16);
                let dot = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(x, y)| x * y).sum::<f64>();
                let cosine = dot(&actual, &reference)
                    / (dot(&actual, &actual) * dot(&reference, &reference)).sqrt();
                eprintln!("prompt={} step={i} {name} cosine={cosine:.4}", ids.len());
                assert!(cosine >= 0.95, "{name}: {cosine}");
            }
            engine.decode_step(token).unwrap();
        }
    }
}
