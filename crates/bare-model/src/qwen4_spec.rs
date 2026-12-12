//! DFlash2 generation over the target-engine interface.

use std::time::Instant;

use crate::dflash2::DFlash2Engine;
use crate::dspark::DraftLenController;
use crate::engine::{GenOutput, MAX_VERIFY_B};
use crate::lookup::SuffixLookup;
use crate::model_engine::SpecTargetEngine;
use crate::sampling::{logits_to_probs, sample_from_probs, sample_residual, Rng, SamplingParams};
use crate::structured::{StructuredEvent, StructuredSampler};

#[derive(Clone, Copy, Debug)]
pub struct SpecOptions {
    pub max_new_tokens: usize,
    pub draft_steps: usize,
}

pub struct DflashOutput {
    pub generation: GenOutput,
    pub steps: usize,
    pub lookup_steps: usize,
    pub accepted: usize,
    pub examined: usize,
}

pub fn generate_dflash2_greedy(
    target: &mut dyn SpecTargetEngine,
    drafter: &mut DFlash2Engine,
    prompt: &[u32],
    options: SpecOptions,
    lookup: Option<&mut SuffixLookup>,
) -> Result<DflashOutput, String> {
    generate_dflash2_stream(target, drafter, prompt, options, lookup, &mut |_| true)
}

pub fn generate_dflash2_stream(
    target: &mut dyn SpecTargetEngine,
    drafter: &mut DFlash2Engine,
    prompt: &[u32],
    options: SpecOptions,
    lookup: Option<&mut SuffixLookup>,
    on_tokens: &mut dyn FnMut(&[u32]) -> bool,
) -> Result<DflashOutput, String> {
    generate(
        target,
        drafter,
        prompt,
        options,
        lookup,
        &mut Policy::new(&SamplingParams::default(), None, on_tokens),
    )
}

pub fn generate_dflash2_sampled_stream(
    target: &mut dyn SpecTargetEngine,
    drafter: &mut DFlash2Engine,
    prompt: &[u32],
    options: SpecOptions,
    sampling: &SamplingParams,
    on_tokens: &mut dyn FnMut(&[u32]) -> bool,
) -> Result<DflashOutput, String> {
    generate(
        target,
        drafter,
        prompt,
        options,
        None,
        &mut Policy::new(sampling, None, on_tokens),
    )
}

pub fn generate_dflash2_structured_stream<'schema>(
    target: &mut dyn SpecTargetEngine,
    drafter: &mut DFlash2Engine,
    prompt: &[u32],
    options: SpecOptions,
    sampling: &SamplingParams,
    sampler: &mut StructuredSampler<'schema>,
    on_event: &mut dyn FnMut(StructuredEvent) -> bool,
) -> Result<DflashOutput, String> {
    generate(
        target,
        drafter,
        prompt,
        options,
        None,
        &mut Policy::new(sampling, Some((sampler, on_event)), &mut |_| true),
    )
}

type StructuredOutput<'a, 'schema> = (
    &'a mut StructuredSampler<'schema>,
    &'a mut dyn FnMut(StructuredEvent) -> bool,
);

struct Policy<'a, 'schema> {
    sampling: &'a SamplingParams,
    rng: Rng,
    structured: Option<StructuredOutput<'a, 'schema>>,
    on_tokens: &'a mut dyn FnMut(&[u32]) -> bool,
}

impl<'a, 'schema> Policy<'a, 'schema> {
    fn new(
        sampling: &'a SamplingParams,
        structured: Option<StructuredOutput<'a, 'schema>>,
        on_tokens: &'a mut dyn FnMut(&[u32]) -> bool,
    ) -> Self {
        Self {
            sampling,
            rng: Rng::from_seed(sampling.seed),
            structured,
            on_tokens,
        }
    }

    fn needs_logits(&self) -> bool {
        self.structured.is_some() || !self.sampling.is_greedy()
    }

    fn select(
        &mut self,
        vocab: usize,
        logits: &[f32],
        greedy: u32,
        proposal: Option<(u32, &[f32])>,
    ) -> Result<u32, String> {
        if self.sampling.is_greedy() {
            return match &mut self.structured {
                Some((sampler, _)) if !sampler.allows(greedy) => {
                    sampler.next(logits, vocab, self.sampling)
                }
                _ => Ok(greedy),
            };
        }
        let p = match &mut self.structured {
            Some((sampler, _)) => sampler.probabilities(logits, vocab, self.sampling)?,
            None => logits_to_probs(
                logits,
                vocab,
                self.sampling.temperature,
                self.sampling.top_p,
            ),
        };
        Ok(match proposal {
            Some((candidate, q)) => {
                let index = candidate as usize;
                if q[index] > 0.0 && self.rng.next_f32() * q[index] < p[index] {
                    candidate
                } else {
                    sample_residual(&p, q, &mut self.rng)
                }
            }
            None => sample_from_probs(&p, &mut self.rng),
        })
    }

    fn emit(&mut self, token: u32) -> Result<bool, String> {
        if let Some((sampler, event)) = &mut self.structured {
            let delta = sampler.accept(token)?;
            let terminal = matches!(delta, StructuredEvent::End);
            return Ok(event(delta) && !terminal);
        }
        Ok((self.on_tokens)(&[token]))
    }
}

fn prefill(
    target: &mut dyn SpecTargetEngine,
    drafter: &mut DFlash2Engine,
    tokens: &[u32],
) -> Result<u32, String> {
    target.prefill_with_taps(tokens, &mut |target, pos, taps, rows| {
        drafter.commit_context(target, taps, pos, rows)
    })
}

fn draft_length(
    lengths: &DraftLenController,
    model: &str,
    needs_logits: bool,
    accepted: usize,
    examined: usize,
) -> usize {
    let k = lengths.current();
    if !lengths.is_adaptive() || model != "qwen4_moe" {
        return k;
    }
    // Keep the existing low-acceptance fallback for every Qwen4 policy.
    if k <= 4 {
        return 2;
    }
    // With per-token acceptance p, five drafts yield roughly (1 + p^3)
    // times as many tokens as two. On GB10 a five-draft step costs about
    // 20% more. Only shorten greedy, unconstrained steps near break-even.
    // Wait for 16 comparisons and require low acceptance across the request
    // as well as the recent draft window. Successful suffix matches count
    // toward request predictability, but never train the draft window.
    if !needs_logits
        && k == 5
        && examined >= 16
        && accepted * 5 <= examined * 3
        && lengths.rolling_accept().is_some_and(|p| p < 0.70)
    {
        return 2;
    }
    k
}

fn generate(
    target: &mut dyn SpecTargetEngine,
    drafter: &mut DFlash2Engine,
    prompt: &[u32],
    options: SpecOptions,
    mut lookup: Option<&mut SuffixLookup>,
    policy: &mut Policy<'_, '_>,
) -> Result<DflashOutput, String> {
    if prompt.is_empty() || prompt.len() > target.max_seq_len() {
        return Err("prompt is empty or exceeds the target context".into());
    }
    let limit = options
        .max_new_tokens
        .min(target.max_seq_len() - prompt.len());
    let mut output = DflashOutput {
        generation: GenOutput {
            token_ids: Vec::new(),
            prefill_ms: 0.0,
            decode_ms: 0.0,
            decode_tok_s: 0.0,
        },
        steps: 0,
        lookup_steps: 0,
        accepted: 0,
        examined: 0,
    };
    if limit == 0 {
        return Ok(output);
    }
    let eos = target.eos_token_ids().to_vec();
    let vocab = target.vocab_size();
    let mut lengths = DraftLenController::new(options.draft_steps);
    let prefill_start = Instant::now();
    let reuse = target.prefix_reuse_len(prompt);
    if reuse == 0 {
        target.reset_caches()?;
    }
    let top = prefill(target, drafter, &prompt[reuse..])?;
    let first = if policy.needs_logits() {
        policy.select(vocab, target.logits(), top, None)?
    } else {
        top
    };
    output.generation.prefill_ms = prefill_start.elapsed().as_secs_f64() * 1_000.0;
    output.generation.token_ids.push(first);
    if let Some(lookup) = lookup.as_deref_mut() {
        lookup.push_tokens(&[first]);
    }
    if !policy.emit(first)? || eos.contains(&first) {
        return Ok(output);
    }
    let max_k = lengths
        .possible_ks()
        .into_iter()
        .max()
        .unwrap_or(1)
        .min(drafter.cfg.block_size.saturating_sub(1))
        .max(1);
    if policy.needs_logits() {
        let verify_ms: Vec<usize> = (1..=max_k + 1).collect();
        target.prewarm_verify_graphs(&verify_ms)?;
    } else {
        let accept_ms: Vec<(usize, bool)> = (1..=max_k + 1).map(|m| (m, false)).collect();
        target.prewarm_accept_graphs(&accept_ms)?;
    }
    drafter.prewarm_draft_graphs(target, 1..=max_k)?;
    let decode_start = Instant::now();
    let mut anchor = first;
    let mut keep_going = true;
    while keep_going && output.generation.token_ids.len() < limit {
        let base = target.pos();
        let remaining = limit - output.generation.token_ids.len();
        let max_draft = MAX_VERIFY_B.min(target.max_seq_len() - base).min(remaining) - 1;
        let adapted_k = draft_length(
            &lengths,
            target.model_type(),
            policy.needs_logits(),
            output.accepted,
            output.examined,
        );
        let k = adapted_k
            .min(drafter.cfg.block_size - 1)
            .min(max_draft);
        let lookup_proposal = lookup
            .as_deref()
            .and_then(|index| {
                index
                    .propose_skip_drafter(max_draft)
                    .or_else(|| index.propose(max_draft))
            })
            .filter(|ids| ids.len() > k);
        let from_lookup = lookup_proposal.is_some();
        let (draft, q) = if let Some(ids) = lookup_proposal {
            (
                std::iter::once(anchor).chain(ids.iter().copied()).collect(),
                Vec::new(),
            )
        } else if k == 0 {
            (vec![anchor], Vec::new())
        } else if policy.sampling.is_greedy() {
            (drafter.draft_block(target, anchor, base, k)?, Vec::new())
        } else {
            drafter.draft_block_sampled(
                target,
                anchor,
                base,
                k,
                policy.sampling,
                &mut policy.rng,
            )?
        };
        let mut accepted = 0;
        let mut examined = 0;
        let mut emitted = Vec::new();
        if !policy.needs_logits() {
            let out = target.verify_accept_commit(&draft, None, remaining)?;
            for (row, &token) in out.emitted.iter().enumerate() {
                let candidate = draft.get(row + 1).copied();
                let matched = candidate == Some(token);
                examined += usize::from(candidate.is_some());
                accepted += usize::from(matched);
                keep_going = policy.emit(token)? && !eos.contains(&token);
                emitted.push(token);
                if !keep_going {
                    break;
                }
            }
            if out.hit_stop {
                keep_going = false;
            }
            let final_step = !keep_going || output.generation.token_ids.len() + out.emitted.len() >= limit;
            if final_step {
                drafter.commit_context(target, out.taps, base, out.emitted.len())?;
            } else if !out.emitted.is_empty() {
                drafter.enqueue_context(target, out.taps, base, out.emitted.len())?;
            }
        } else {
            let verification = if draft.len() == 1 {
                None
            } else {
                let (greedy, taps) = target.verify_block_argmax(&draft)?;
                if greedy.len() != draft.len() {
                    return Err("target returned the wrong number of verify rows".into());
                }
                let has_rows = target.logits().len() == draft.len() * vocab;
                has_rows.then_some((greedy, taps))
            };
            if let Some((greedy, taps)) = verification {
                let all_logits = target.logits();
                for (row, &top) in greedy.iter().enumerate() {
                    let logits = &all_logits[row * vocab..(row + 1) * vocab];
                    let candidate = draft.get(row + 1).copied();
                    let proposal = candidate.zip(q.get(row).map(Vec::as_slice));
                    let token = policy.select(vocab, logits, top, proposal)?;
                    let matched = candidate == Some(token);
                    examined += usize::from(candidate.is_some());
                    accepted += usize::from(matched);
                    keep_going = policy.emit(token)? && !eos.contains(&token);
                    emitted.push(token);
                    if !keep_going || !matched {
                        break;
                    }
                }
                target.commit_verified(emitted.len())?;
                drafter.commit_context(target, taps, base, emitted.len())?;
            } else {
                // Older targets can provide the committed token's logits without
                // exposing their speculative rows to the model-agnostic driver.
                let top = target.decode_with_taps(anchor, &mut |target, pos, taps, rows| {
                    drafter.commit_context(target, taps, pos, rows)
                })?;
                let token = policy.select(vocab, target.logits(), top, None)?;
                keep_going = policy.emit(token)? && !eos.contains(&token);
                emitted.push(token);
            }
        }
        if let Some(index) = lookup.as_deref_mut() {
            index.push_tokens(&emitted);
            if from_lookup {
                index.observe(accepted, examined);
            }
        }
        if !from_lookup {
            lengths.observe(accepted, examined);
        }
        output.steps += 1;
        output.lookup_steps += usize::from(from_lookup);
        output.accepted += accepted;
        output.examined += examined;
        anchor = *emitted.last().ok_or("verified step emitted no tokens")?;
        output.generation.token_ids.extend(emitted);
    }
    output.generation.decode_ms = decode_start.elapsed().as_secs_f64() * 1_000.0;
    if output.generation.decode_ms > 0.0 {
        output.generation.decode_tok_s =
            (output.generation.token_ids.len() - 1) as f64 * 1_000.0 / output.generation.decode_ms;
    }
    Ok(output)
}

#[cfg(test)]
mod draft_length_tests {
    use super::*;

    #[test]
    fn only_auto_greedy_qwen4_uses_shorter_drafts() {
        let mut lengths = DraftLenController::new(0);
        for _ in 0..4 {
            lengths.observe(3, 5);
        }
        assert_eq!(lengths.current(), 5);
        assert_eq!(draft_length(&lengths, "qwen4_moe", false, 12, 20), 2);
        assert_eq!(draft_length(&lengths, "qwen4_moe", true, 12, 20), 5);
        assert_eq!(draft_length(&lengths, "other", false, 12, 20), 5);
        // A short dip on an otherwise predictable stream should not cut K.
        assert_eq!(draft_length(&lengths, "qwen4_moe", false, 85, 100), 5);
        assert_eq!(draft_length(&lengths, "qwen4_moe", false, 5, 9), 5);
        for k in 1..=7 {
            let mut fixed = DraftLenController::new(k);
            for _ in 0..8 {
                fixed.observe(0, 1);
            }
            assert_eq!(draft_length(&fixed, "qwen4_moe", false, 0, 8), k);
        }
    }

    #[test]
    fn preserves_warmup_low_acceptance_and_recovery() {
        let mut lengths = DraftLenController::new(0);
        for _ in 0..3 {
            lengths.observe(0, 1);
            assert_eq!(draft_length(&lengths, "qwen4_moe", false, 12, 20), 5);
        }
        lengths.observe(0, 1);
        assert_eq!(draft_length(&lengths, "qwen4_moe", true, 0, 4), 2);
        assert_eq!(draft_length(&lengths, "other", false, 0, 4), 4);
        for _ in 0..8 {
            lengths.observe(3, 4);
        }
        assert_eq!(draft_length(&lengths, "qwen4_moe", false, 12, 20), 5);
        for _ in 0..8 {
            lengths.observe(7, 7);
        }
        assert_eq!(draft_length(&lengths, "qwen4_moe", false, 40, 60), 7);
    }
}
