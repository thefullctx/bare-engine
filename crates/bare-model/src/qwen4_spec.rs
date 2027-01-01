//! DFlash2 generation over the target-engine interface.

use std::time::Instant;

use bare_cuda::qwen4_kernels::{SurvivorCut, VERIFY_SURVIVOR_MAX_TOP_K};

use crate::dflash2::{DFlash2Engine, DraftTree};
use crate::dspark::DraftLenController;
use crate::engine::{GenOutput, MAX_VERIFY_B};
use crate::lookup::{append_lookup_continuation, SuffixLookup};
use crate::model_engine::SpecTargetEngine;
use crate::sampling::{Rng, SamplingParams, SamplingScratch, SparseProposal, TargetProbs, TokenHistory};
use crate::structured::{StructuredEvent, StructuredSampler};
use crate::xray::{Proposal, Source, Tap};

/// Per verified row, every logit that passed a [`SurvivorCut`] as `(token id, logit)` by
/// ascending id. `None` marks a row that needs its full logits.
pub type SurvivorRows = Vec<Option<Vec<(u32, f32)>>>;

/// A speculation target that can report which logits of a sampled verify step can carry
/// probability, which spares the host a copy of `[rows, vocab]` logits.
pub trait Qwen4SpecTarget: SpecTargetEngine {
    /// Survivors of the block last passed to `verify_block_argmax` and not yet committed.
    /// `None` when the target has no sparse path; `logits()` stays valid either way.
    fn verify_survivors(&mut self, cut: SurvivorCut) -> Result<Option<SurvivorRows>, String>;
}

#[derive(Clone, Copy, Debug)]
pub struct SpecOptions {
    pub max_new_tokens: usize,
    pub draft_steps: usize,
}

/// Number of draft positions a verify step can carry (the anchor row excluded).
pub const DRAFT_POSITIONS: usize = MAX_VERIFY_B - 1;

/// Per-position speculative acceptance, accumulated on the host.
///
/// Position `i` is the `i`-th proposed token after the anchor. For every verify
/// step, `proposed_by_pos[i]` counts a proposal that reached position `i` and
/// `accepted_by_pos[i]` counts one whose first `i + 1` proposals were all
/// accepted, so `accepted_by_pos[i] / proposed_by_pos[i]` is the probability
/// that a chain proposed to depth `i` survives it. Positions a request stop
/// (EOS, length, cancellation) cut off before comparison are not counted.
///
/// The counters are fed from the accepted-prefix length the verify path already
/// copied to the host to commit the step: recording adds no device query.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PositionAcceptance {
    pub accepted_by_pos: [usize; DRAFT_POSITIONS],
    pub proposed_by_pos: [usize; DRAFT_POSITIONS],
}

impl PositionAcceptance {
    /// Record one verify step with `proposed` draft tokens, of which `examined`
    /// were compared against the target and the first `accepted` matched.
    ///
    /// A rejection (`accepted < examined`) means every proposed position was
    /// live; otherwise the step ended at `examined` by a stop or by running out
    /// of proposals, and later positions were never put to the test.
    pub fn record(&mut self, proposed: usize, accepted: usize, examined: usize) {
        let examined = examined.min(proposed);
        let accepted = accepted.min(examined);
        let live = if accepted < examined { proposed } else { examined };
        for slot in &mut self.proposed_by_pos[..live.min(DRAFT_POSITIONS)] {
            *slot += 1;
        }
        for slot in &mut self.accepted_by_pos[..accepted.min(DRAFT_POSITIONS)] {
            *slot += 1;
        }
    }

    /// Survival rate at draft position `pos`, if any proposal reached it.
    pub fn rate(&self, pos: usize) -> Option<f64> {
        let proposed = *self.proposed_by_pos.get(pos)?;
        (proposed > 0).then(|| self.accepted_by_pos[pos] as f64 / proposed as f64)
    }

    /// Total accepted draft tokens (equals the step loop's `accepted` sum).
    pub fn accepted(&self) -> usize {
        self.accepted_by_pos.iter().sum()
    }

    /// Total draft positions put to the test.
    pub fn proposed(&self) -> usize {
        self.proposed_by_pos.iter().sum()
    }
}

pub struct DflashOutput {
    pub generation: GenOutput,
    pub steps: usize,
    pub lookup_steps: usize,
    pub accepted: usize,
    pub examined: usize,
    /// Every verified proposal row, DFlash2 and suffix lookup alike.
    pub positions: PositionAcceptance,
    /// Rows DFlash2 itself drafted (lookup skips and appended rows excluded).
    pub drafter_positions: PositionAcceptance,
}

impl DflashOutput {
    /// Mean accepted draft tokens per verify step, `None` when no step ran.
    pub fn accepted_per_round(&self) -> Option<f64> {
        (self.steps > 0).then(|| self.accepted as f64 / self.steps as f64)
    }
}

pub fn generate_dflash2_greedy(
    target: &mut dyn Qwen4SpecTarget,
    drafter: &mut DFlash2Engine,
    prompt: &[u32],
    options: SpecOptions,
    lookup: Option<&mut SuffixLookup>,
) -> Result<DflashOutput, String> {
    generate_dflash2_stream(target, drafter, prompt, options, lookup, &mut |_| true)
}

pub fn generate_dflash2_stream(
    target: &mut dyn Qwen4SpecTarget,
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
    target: &mut dyn Qwen4SpecTarget,
    drafter: &mut DFlash2Engine,
    prompt: &[u32],
    options: SpecOptions,
    sampling: &SamplingParams,
    on_tokens: &mut dyn FnMut(&[u32]) -> bool,
) -> Result<DflashOutput, String> {
    generate_dflash2_sampled_with_lookup(
        target, drafter, prompt, options, sampling, &mut SuffixLookup::new(prompt), on_tokens,
    )
}

/// Reuse the caller's verified history index for fixed proposals.
pub fn generate_dflash2_sampled_with_lookup(
    target: &mut dyn Qwen4SpecTarget,
    drafter: &mut DFlash2Engine,
    prompt: &[u32],
    options: SpecOptions,
    sampling: &SamplingParams,
    lookup: &mut SuffixLookup,
    on_tokens: &mut dyn FnMut(&[u32]) -> bool,
) -> Result<DflashOutput, String> {
    generate(
        target,
        drafter,
        prompt,
        options,
        Some(lookup),
        &mut Policy::new(sampling, None, on_tokens),
    )
}

pub fn generate_dflash2_structured_stream<'schema>(
    target: &mut dyn Qwen4SpecTarget,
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
    tap: Tap,
    /// Penalty context for unstructured sampling; structured samplers keep their own.
    history: TokenHistory,
    /// Reused target-distribution buffers: no vocabulary-sized allocation per verify row.
    scratch: SamplingScratch,
    /// Survivor logits of one row, and its distribution over vocabulary ids.
    compact: Vec<f32>,
    sparse: Vec<(u32, f32)>,
}

/// Draws the token of a verified row whose target distribution is `p`.
fn draw(
    p: TargetProbs<'_>,
    proposal: Option<(u32, Option<&SparseProposal>)>,
    rng: &mut Rng,
) -> Result<u32, String> {
    Ok(match proposal {
        Some((candidate, None)) => {
            if candidate as usize >= p.len() {
                return Err("lookup token outside Qwen4 vocabulary".into());
            }
            p.sample_fixed(candidate, rng)
        }
        Some((candidate, Some(q))) => p.verify(candidate, q, rng),
        None => p.sample(rng),
    })
}

/// The cutoff that keeps every token `sampling` can give probability to, or `None` when only
/// the full logits will do.
///
/// A `top_k` cutoff is used whenever it fits: the softmax then runs over those `k` tokens
/// alone, so a later `min_p` / `top_p` sees exactly the values of the dense path. A `min_p`
/// cutoff compares the FP32 softmax exponent with `ln(min_p)`, lowered by more than the
/// rounding of `exp` and `ln`; the host then applies the exact `min_p` rule to the survivors.
fn survivor_cut(sampling: &SamplingParams, structured: bool) -> Option<SurvivorCut> {
    if sampling.is_greedy() || structured || sampling.has_penalties() {
        return None;
    }
    if (1..=VERIFY_SURVIVOR_MAX_TOP_K).contains(&sampling.top_k) {
        return Some(SurvivorCut::TopK(sampling.top_k as u32));
    }
    // `min_p > 1` rejects even the most likely token; leave that to the dense path.
    (sampling.min_p > 0.0 && sampling.min_p <= 1.0).then(|| {
        let ln = sampling.min_p.ln();
        SurvivorCut::MinP {
            inv_t: 1.0 / sampling.temperature.max(1e-6),
            log_cut: ln - 1e-5 * (1.0 + ln.abs()),
        }
    })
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
            tap: Tap::default(),
            history: TokenHistory::default(),
            scratch: SamplingScratch::default(),
            compact: Vec::new(),
            sparse: Vec::new(),
        }
    }

    fn survivor_cut(&self) -> Option<SurvivorCut> {
        survivor_cut(self.sampling, self.structured.is_some())
    }

    /// [`Self::select`] from the survivors of [`Self::survivor_cut`] instead of full logits.
    /// Runs the shared sampling arithmetic on the survivors in token order, then restores their
    /// ids. Bit-identical to the dense path for a `top_k` cutoff. For a `min_p` cutoff the
    /// distribution is the same, but the dense softmax first divides by the mass of the tokens
    /// `min_p` drops, so probabilities can differ from it by FP32 summation rounding.
    fn select_survivors(
        &mut self,
        vocab: usize,
        survivors: &[(u32, f32)],
        proposal: Option<(u32, Option<&SparseProposal>)>,
    ) -> Result<u32, String> {
        self.compact.clear();
        self.compact.extend(survivors.iter().map(|s| s.1));
        self.sparse.clear();
        let id = |i: usize| survivors[i].0;
        match self.scratch.target_probs(self.sampling, &self.compact, survivors.len(), &self.history, &[]) {
            TargetProbs::Sparse { entries, .. } => {
                self.sparse.extend(entries.iter().map(|&(i, p)| (id(i as usize), p)))
            }
            TargetProbs::Dense(p) => self
                .sparse
                .extend(p.iter().enumerate().filter(|e| *e.1 > 0.0).map(|(i, &p)| (id(i), p))),
        }
        draw(TargetProbs::Sparse { n: vocab, entries: &self.sparse }, proposal, &mut self.rng)
    }

    /// Seeds the penalty context with the full prompt; free when penalties are off.
    fn start(&mut self, prompt: &[u32]) {
        if !self.sampling.has_penalties() {
            return;
        }
        match &mut self.structured {
            Some((sampler, _)) => sampler.set_history(self.sampling.history(prompt)),
            None => self.history = self.sampling.history(prompt),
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
        proposal: Option<(u32, Option<&SparseProposal>)>,
    ) -> Result<u32, String> {
        if self.sampling.is_greedy() {
            return match &mut self.structured {
                Some((sampler, _)) if !sampler.allows(greedy) => {
                    sampler.next(logits, vocab, self.sampling)
                }
                _ => Ok(greedy),
            };
        }
        let structured_p;
        let p = match &mut self.structured {
            Some((sampler, _)) => {
                structured_p = sampler.probabilities(logits, vocab, self.sampling)?;
                TargetProbs::Dense(&structured_p)
            }
            None => self.scratch.target_probs(self.sampling, logits, vocab, &self.history, &[]),
        };
        draw(p, proposal, &mut self.rng)
    }

    /// Shows a proposal before the target's verdict. An unstructured callback gets an empty
    /// slice for it, and only while someone watches.
    fn show_xray(&mut self, proposal: impl FnOnce() -> Proposal) {
        self.tap.publish(proposal);
        if self.structured.is_none() && self.tap.active() {
            (self.on_tokens)(&[]);
        }
    }

    fn emit(&mut self, token: u32) -> Result<bool, String> {
        if let Some((sampler, event)) = &mut self.structured {
            self.tap.emitted(token);
            let delta = sampler.accept(token)?;
            let terminal = matches!(delta, StructuredEvent::End);
            return Ok(event(delta) && !terminal);
        }
        self.history.push(token);
        Ok((self.on_tokens)(&[token]))
    }
}

fn prefill(
    target: &mut dyn Qwen4SpecTarget,
    drafter: &mut DFlash2Engine,
    tokens: &[u32],
) -> Result<u32, String> {
    let end = target.pos() + tokens.len();
    let window_start = crate::qwen4_engine::dflash2_live_window_start(end, drafter.ctx_ring_len());
    target.prefill_with_taps(tokens, &mut |target, pos, taps, rows| {
        drafter.commit_context_from(target, taps, pos, rows, window_start)
    })
}

fn draft_length(
    lengths: &DraftLenController,
    model: &str,
    structured: bool,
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
    // 20% more. Only shorten unconstrained steps near break-even, greedy or
    // sampled: speculative sampling keeps the target distribution for any K,
    // though a seeded request draws different random numbers when K changes.
    // Wait for 16 comparisons and require low acceptance across the request
    // as well as the recent draft window. Successful suffix matches count
    // toward request predictability, but never train the draft window.
    if !structured
        && k == 5
        && examined >= 16
        && accepted * 5 <= examined * 3
        && lengths.rolling_accept().is_some_and(|p| p < 0.70)
    {
        return 2;
    }
    k
}

/// The `(accepted, examined)` share of a verify step that falls on the first
/// `drafted` rows, the ones DFlash2 proposed before any A3 lookup append.
///
/// Acceptance is a prefix, so the drafter's share is a clamp: a rejection in
/// the appended tail leaves every drafted row accepted, and a rejection inside
/// the drafted rows is the drafter's own.
fn drafter_share(accepted: usize, examined: usize, drafted: usize) -> (usize, usize) {
    (accepted.min(drafted), examined.min(drafted))
}

/// Score-margin ceiling (`top1 - top2`) below which an early DFlash2 position spawns a
/// runner-up branch into spare `M <= 8` verify slots (`BARE_QWEN4_TREE_VERIFY=0` disables).
fn qwen4_tree_margin_cap(model: &str, greedy_no_logits: bool) -> f32 {
    if !greedy_no_logits || model != "qwen4_moe" {
        return 0.0;
    }
    if std::env::var("BARE_QWEN4_TREE_VERIFY").as_deref() == Ok("0") {
        return 0.0;
    }
    if let Ok(raw) = std::env::var("BARE_QWEN4_TREE_MARGIN") {
        if let Ok(v) = raw.trim().parse::<f32>() {
            return if v.is_finite() && v > 0.0 { v } else { 0.0 };
        }
    }
    2.2
}

/// Grafts up to two zero-backbone-cost runner-up branches from [`DraftTree`] into spare
/// `M <= 8` verify slots at uncertain early draft steps (`s < 3`, `margin[s] < margin_cap`).
/// High-confidence chains (`margin >= margin_cap`) stay linear (`None`) so no extra MoE
/// experts are activated unnecessarily.
fn extend_draft_tree(
    mut draft: Vec<u32>,
    drafted: usize,
    tree: &DraftTree,
    max_nodes: usize,
    remaining: usize,
    margin_cap: f32,
) -> (Vec<u32>, Option<Vec<i32>>) {
    let max_nodes = max_nodes.min(MAX_VERIFY_B);
    if margin_cap <= 0.0
        || drafted < 5
        || draft.len() >= max_nodes
        || remaining <= draft.len()
    {
        return (draft, None);
    }
    let horizon = drafted.min(3).min(tree.alt.len()).min(tree.margin.len());
    let mut cands: Vec<(usize, f32)> = (0..horizon)
        .filter_map(|s| {
            let m = tree.margin[s];
            let alt = tree.alt[s];
            (m.is_finite() && m < margin_cap && draft.get(s + 1).copied() != Some(alt))
                .then_some((s, m + 0.35 * (s as f32)))
        })
        .collect();
    if cands.is_empty() {
        return (draft, None);
    }
    cands.sort_by(|a, b| a.1.total_cmp(&b.1));
    let mut parents: Vec<i32> = (-1..(draft.len() as i32 - 1)).collect();
    let (s0, p0) = cands[0];
    let alt0_idx = draft.len();
    draft.push(tree.alt[s0]);
    parents.push(s0 as i32);

    if draft.len() < max_nodes {
        let second_branch = cands.get(1).copied();
        let can_extend_alt0 = s0 <= 1
            && tree.margin[s0] <= 1.6
            && remaining > s0 + 2
            && tree.alt_next.get(s0).copied().flatten().is_some();
        if let Some((s1, _)) = second_branch.filter(|&(_, p1)| !can_extend_alt0 || p1 < p0 + 0.5) {
            draft.push(tree.alt[s1]);
            parents.push(s1 as i32);
        } else if can_extend_alt0 {
            if let Some(next0) = tree.alt_next[s0] {
                draft.push(next0);
                parents.push(alt0_idx as i32);
            }
        } else if let Some((s1, _)) = second_branch {
            draft.push(tree.alt[s1]);
            parents.push(s1 as i32);
        }
    }
    (draft, Some(parents))
}

/// Fill spare verify rows with a suffix-lookup continuation of the drafted chain.
///
/// Returns `(draft, appended)`. When a high-confidence lookup already replaced
/// the drafter, or the draft already fills the verify width, this is a no-op.
/// Otherwise the continuation is aligned to the drafted prefix by
/// [`append_lookup_continuation`] and capped at the target's verify width.
/// Pure host logic: every appended token is later verified by the target.
fn lookup_extend_draft(
    draft: Vec<u32>,
    lookup: Option<&SuffixLookup>,
    max_draft: usize,
    from_lookup: bool,
) -> (Vec<u32>, usize) {
    if from_lookup || draft.len() > max_draft {
        return (draft, 0);
    }
    let Some(index) = lookup else {
        return (draft, 0);
    };
    let Some(continuation) = index.propose(index.proposal_limit(max_draft)) else {
        return (draft, 0);
    };
    let before = draft.len();
    let extended = append_lookup_continuation(&draft, continuation, max_draft + 1);
    let appended = extended.len() - before;
    (extended, appended)
}

/// Where row `row` of a verified block comes from: the chain of the drafter, `appended` rows of
/// the lookup (A3), then the drafter's tree branches.
fn row_source(row: usize, drafted: usize, appended: usize, from_lookup: bool) -> Source {
    if from_lookup || (drafted + 1..=drafted + appended).contains(&row) {
        Source::Lookup
    } else {
        Source::Dflash2
    }
}

/// Lookup continuation that replaces the neural drafter, if any.
///
/// Greedy mode skips DFlash2 only when the match is strictly longer than `k`.
/// A shorter continuation stays on the drafter and is appended into spare
/// verify rows by [`lookup_extend_draft`]. Sampled mode also accepts a fixed
/// proposal of length `k` (exact speculative sampling).
fn lookup_replaces_drafter(
    index: &SuffixLookup,
    lookup_limit: usize,
    k: usize,
    greedy: bool,
) -> Option<&[u32]> {
    if greedy {
        index
            .propose_skip_drafter(lookup_limit)
            .or_else(|| index.propose(lookup_limit))
            .filter(|ids| ids.len() > k)
    } else {
        index
            .propose_skip_drafter(lookup_limit)
            .or_else(|| index.propose(lookup_limit))
            .filter(|ids| ids.len() >= k)
    }
}

/// Host-side, one-step-ahead draft-length selector for ordinary Qwen4 decode.
///
/// The K for the upcoming verify step is chosen from the acceptance history
/// already reported by the fused verify/accept graph. All state is host-side
/// integer/float math, so the decode hot path gains no host-device sync: the
/// acceptance counters are produced by the same single sync that commits the
/// previous step.
///
/// Two signals feed [`draft_length`]:
/// - the DFlash2 window ([`DraftLenController`]) learns only from rows DFlash2
///   drafted itself. Lookup rows appended into spare verify rows (A3) are
///   excluded: a rejection there is not a drafter miss, and a match there is
///   not a drafter hit.
/// - request predictability counts every verified row, lookup included. It is
///   the request total until [`Self::HORIZON`] rows have been examined, then
///   decays by halving, so a request that turns from code to prose can still
///   shorten its drafts instead of being held at K = 5 by its early history.
#[derive(Debug, Clone)]
struct AdaptiveDraftLen {
    controller: DraftLenController,
    /// Per-step `(accepted, examined)` over the last 8 verify steps, newest last.
    recent: Vec<(usize, usize)>,
    /// Decayed request-level `(accepted, examined)`, every verified row.
    request: (usize, usize),
}

impl AdaptiveDraftLen {
    const WINDOW: usize = 8;
    /// Examined rows remembered at full weight by the request signal; it halves
    /// once it reaches twice this, so it always spans 256..512 recent rows.
    const HORIZON: usize = 256;

    fn new(draft_steps: usize) -> Self {
        Self {
            controller: DraftLenController::new(draft_steps),
            recent: Vec::with_capacity(Self::WINDOW),
            request: (0, 0),
        }
    }

    /// Account one verified step toward request predictability.
    fn note_request(&mut self, accepted: usize, examined: usize) {
        self.request.0 += accepted;
        self.request.1 += examined;
        if self.request.1 >= 2 * Self::HORIZON {
            self.request = (self.request.0 / 2, self.request.1 / 2);
        }
    }

    /// Decayed request-level `(accepted, examined)` for [`Self::decide`].
    fn request(&self) -> (usize, usize) {
        self.request
    }

    #[cfg(test)]
    fn current(&self) -> usize {
        self.controller.current()
    }

    fn possible_ks(&self) -> Vec<usize> {
        self.controller.possible_ks()
    }

    #[cfg(test)]
    fn switches(&self) -> usize {
        self.controller.switches()
    }

    /// Choose the next step's K from the acceptance accumulated so far. This is
    /// a pure host decision; no device query is involved.
    fn decide(&self, model: &str, structured: bool, accepted: usize, examined: usize) -> usize {
        draft_length(&self.controller, model, structured, accepted, examined)
    }

    /// Record the just-completed step, advancing the one-step-ahead history.
    fn observe(&mut self, accepted: usize, examined: usize) {
        if self.controller.is_adaptive() {
            if self.recent.len() == Self::WINDOW {
                self.recent.remove(0);
            }
            self.recent.push((accepted, examined));
        }
        self.controller.observe(accepted, examined);
    }

    /// Mean acceptance over the recent per-step window (host-only telemetry).
    #[cfg(test)]
    fn recent_accept(&self) -> Option<f64> {
        if self.recent.is_empty() {
            return None;
        }
        let (accepted, examined) = self
            .recent
            .iter()
            .fold((0usize, 0usize), |(a, e), &(x, y)| (a + x, e + y));
        (examined > 0).then_some(accepted as f64 / examined as f64)
    }
}

fn generate(
    target: &mut dyn Qwen4SpecTarget,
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
        positions: PositionAcceptance::default(),
        drafter_positions: PositionAcceptance::default(),
    };
    if limit == 0 {
        return Ok(output);
    }
    policy.tap = drafter.tap.clone();
    let eos = target.eos_token_ids().to_vec();
    let vocab = target.vocab_size();
    let mut lengths = AdaptiveDraftLen::new(options.draft_steps);
    let prefill_start = Instant::now();
    let reuse = target.prefix_reuse_len(prompt);
    if reuse == 0 {
        target.reset_caches()?;
    }
    let top = prefill(target, drafter, &prompt[reuse..])?;
    policy.start(prompt);
    let first = if policy.needs_logits() {
        policy.select(vocab, target.logits(), top, None)?
    } else {
        top
    };
    output.generation.prefill_ms = prefill_start.elapsed().as_secs_f64() * 1_000.0;
    output.generation.token_ids.push(first);
    if let Some(lookup) = lookup.as_deref_mut() {
        lookup.set_max_verify_width(MAX_VERIFY_B);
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
    let tree_margin = qwen4_tree_margin_cap(target.model_type(), !policy.needs_logits());
    if policy.needs_logits() {
        let verify_ms: Vec<usize> = (1..=max_k + 1).collect();
        target.prewarm_verify_graphs(&verify_ms)?;
        drafter.prewarm_draft_graphs(target, 1..=max_k)?;
    } else if tree_margin > 0.0 {
        let mut accept_ms: Vec<(usize, bool)> = (1..=max_k + 1).map(|m| (m, false)).collect();
        for m in 3..=MAX_VERIFY_B {
            accept_ms.push((m, true));
        }
        target.prewarm_accept_graphs(&accept_ms)?;
        drafter.prewarm_tree_draft_graphs(target, 1..=max_k)?;
    } else {
        let accept_ms: Vec<(usize, bool)> = (1..=max_k + 1).map(|m| (m, false)).collect();
        target.prewarm_accept_graphs(&accept_ms)?;
        drafter.prewarm_draft_graphs(target, 1..=max_k)?;
    }
    let decode_start = Instant::now();
    let mut anchor = first;
    let mut keep_going = true;
    while keep_going && output.generation.token_ids.len() < limit {
        let base = target.pos();
        let remaining = limit - output.generation.token_ids.len();
        let max_draft = MAX_VERIFY_B.min(target.max_seq_len() - base).min(remaining) - 1;
        // A2: pick K for this step from the acceptance history seen so far.
        let (request_accepted, request_examined) = lengths.request();
        let adapted_k = lengths.decide(
            target.model_type(),
            policy.structured.is_some(),
            request_accepted,
            request_examined,
        );
        let k = adapted_k
            .min(drafter.cfg.block_size - 1)
            .min(max_draft);
        // A lookup continuation longer than the neural draft skips DFlash2.
        // Greedy mode requires a strict surplus (`> k`); a shorter match stays
        // on the drafter and is appended into spare verify rows below (A3).
        // Sampled mode also accepts a fixed proposal of length `k`.
        let lookup_proposal = lookup.as_deref().and_then(|index| {
            lookup_replaces_drafter(
                index,
                index.proposal_limit(max_draft),
                k,
                policy.sampling.is_greedy(),
            )
        });
        let from_lookup = lookup_proposal.is_some();
        let mut draft_tree_info: Option<DraftTree> = None;
        let (draft, q) = if let Some(ids) = lookup_proposal {
            (
                std::iter::once(anchor).chain(ids.iter().copied()).collect(),
                Vec::new(),
            )
        } else if k == 0 {
            (vec![anchor], Vec::new())
        } else if policy.sampling.is_greedy() && tree_margin > 0.0 {
            let t = drafter.draft_tree(target, anchor, base, k)?;
            let chain = t.chain.clone();
            draft_tree_info = Some(t);
            (chain, Vec::new())
        } else if policy.sampling.is_greedy() {
            (drafter.draft_block(target, anchor, base, k)?, Vec::new())
        } else {
            drafter.draft_block_sampled_sparse(
                target,
                anchor,
                base,
                k,
                policy.sampling,
                &policy.history,
                &mut policy.rng,
            )?
        };

        // A3: fill spare verify rows with a lookup continuation aligned to the
        // drafted prefix. The target verifies every appended row identically,
        // so greedy output is unchanged by construction. Sampled rows without
        // a proposal q fall back to the target's own distribution.
        let drafted_chain_len = draft.len() - 1;
        let (draft, appended) =
            lookup_extend_draft(draft, lookup.as_deref(), max_draft, from_lookup);
        let chain_proposed = draft.len() - 1;
        let max_tree_nodes = MAX_VERIFY_B.min(target.max_seq_len() - base);
        let (draft, tree_parents) = match draft_tree_info.as_ref() {
            Some(t) if !from_lookup => extend_draft_tree(
                draft,
                drafted_chain_len,
                t,
                max_tree_nodes,
                remaining,
                tree_margin,
            ),
            _ => (draft, None),
        };
        policy.show_xray(|| {
            let parents = tree_parents.as_deref();
            Proposal::rows(&draft, parents, |row| {
                row_source(row, drafted_chain_len, appended, from_lookup)
            })
        });

        let mut accepted = 0;
        let mut examined = 0;
        let mut chain_accepted = 0;
        let chain_examined;
        let mut emitted = Vec::new();
        if !policy.needs_logits() {
            let out = target.verify_accept_commit(&draft, tree_parents.as_deref(), remaining)?;
            if tree_parents.is_some() {
                let mut on_chain = true;
                for (step_idx, &token) in out.emitted.iter().enumerate() {
                    if step_idx > 0 {
                        accepted += 1;
                        let node = out.path.get(step_idx).copied().unwrap_or(usize::MAX);
                        if on_chain && node == step_idx && step_idx <= chain_proposed {
                            chain_accepted += 1;
                        } else {
                            on_chain = false;
                        }
                    }
                    keep_going = policy.emit(token)? && !eos.contains(&token);
                    emitted.push(token);
                    if !keep_going {
                        break;
                    }
                }
                let max_depth_proposed = chain_proposed.max(accepted);
                examined = if out.hit_stop || accepted >= max_depth_proposed {
                    accepted
                } else {
                    accepted + 1
                };
                chain_examined = if on_chain && (out.hit_stop || chain_accepted >= chain_proposed) {
                    chain_accepted
                } else {
                    (chain_accepted + 1).min(chain_proposed)
                };
            } else {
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
                chain_accepted = accepted;
                chain_examined = examined;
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
                let survivors = match policy.survivor_cut() {
                    Some(cut) => target.verify_survivors(cut)?,
                    None => None,
                };
                if survivors.as_ref().is_some_and(|rows| rows.len() != draft.len()) {
                    return Err("target returned the wrong number of survivor rows".into());
                }
                // `logits()` copies every row to the host, so only ask without survivors.
                let has_rows =
                    survivors.is_some() || target.logits().len() == draft.len() * vocab;
                has_rows.then_some((greedy, taps, survivors))
            };
            if let Some((greedy, taps, survivors)) = verification {
                for (row, &top) in greedy.iter().enumerate() {
                    let sparse = survivors.as_ref().and_then(|rows| rows[row].as_deref());
                    let candidate = draft.get(row + 1).copied();
                    let proposal = if from_lookup {
                        candidate.map(|id| (id, None))
                    } else {
                        candidate.zip(q.get(row).map(Some))
                    };
                    let token = match sparse {
                        Some(pairs) if !pairs.is_empty() => {
                            policy.select_survivors(vocab, pairs, proposal)?
                        }
                        // No sparse path, or this row overflowed it: full logits.
                        _ => {
                            let logits = target
                                .logits()
                                .get(row * vocab..(row + 1) * vocab)
                                .ok_or("target returned no logits for a verify row")?;
                            policy.select(vocab, logits, top, proposal)?
                        }
                    };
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
                // Like the greedy path: only the final step waits for the drafter context;
                // otherwise it stays queued on the stream ahead of the next draft.
                let final_step =
                    !keep_going || output.generation.token_ids.len() + emitted.len() >= limit;
                if final_step {
                    drafter.commit_context(target, taps, base, emitted.len())?;
                } else {
                    drafter.enqueue_context(target, taps, base, emitted.len())?;
                }
            } else {
                // Older targets can provide the committed token's logits without
                // exposing their speculative rows to the model-agnostic driver.
                policy.tap.publish(|| Proposal::plain(anchor));
                let top = target.decode_with_taps(anchor, &mut |target, pos, taps, rows| {
                    drafter.commit_context(target, taps, pos, rows)
                })?;
                let token = policy.select(vocab, target.logits(), top, None)?;
                keep_going = policy.emit(token)? && !eos.contains(&token);
                emitted.push(token);
            }
            chain_accepted = accepted;
            chain_examined = examined;
        }
        if let Some(index) = lookup.as_deref_mut() {
            index.push_tokens(&emitted);
            if from_lookup || appended > 0 {
                index.observe(chain_accepted, chain_examined);
            }
        }
        // Rows past the drafter's own were appended from the lookup (A3) or tree branches.
        let proposed = chain_proposed.max(accepted);
        output.positions.record(proposed, accepted, examined);
        lengths.note_request(accepted, examined);
        if !from_lookup {
            // The DFlash2 controller only learns from primary-chain rows DFlash2 drafted.
            let drafted = chain_proposed - appended;
            let (drafter_accepted, drafter_examined) =
                drafter_share(chain_accepted, chain_examined, drafted);
            output
                .drafter_positions
                .record(drafted, drafter_accepted, drafter_examined);
            lengths.observe(drafter_accepted, drafter_examined);
        }
        output.steps += 1;
        output.lookup_steps += usize::from(from_lookup || appended > 0);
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
    fn only_auto_unstructured_qwen4_uses_shorter_drafts() {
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
    fn greedy_and_sampled_back_off_but_structured_does_not() {
        let greedy = SamplingParams::default();
        let sampled = SamplingParams { temperature: 0.7, top_k: 20, ..Default::default() };
        let mut lengths = DraftLenController::new(0);
        (0..4).for_each(|_| lengths.observe(3, 5));
        assert_eq!(lengths.current(), 5);
        for sampling in [&greedy, &sampled] {
            let mut on_tokens = |_: &[u32]| true;
            let policy = Policy::new(sampling, None, &mut on_tokens);
            assert_eq!(policy.needs_logits(), !sampling.is_greedy());
            let k = |a, e| draft_length(&lengths, "qwen4_moe", policy.structured.is_some(), a, e);
            assert_eq!(k(12, 20), 2);
            assert_eq!(k(9, 15), 5, "needs 16 examined rows");
            assert_eq!(k(85, 100), 5, "the request is predictable");
        }
        // Structured requests, sampled or greedy, keep K = 5 until the controller drops it.
        assert_eq!(draft_length(&lengths, "qwen4_moe", true, 12, 20), 5);
        // A recent window at or above 70% keeps K for everyone.
        let mut recent = DraftLenController::new(0);
        (0..4).for_each(|_| recent.observe(3, 4));
        assert_eq!(recent.current(), 5);
        assert_eq!(draft_length(&recent, "qwen4_moe", false, 12, 20), 5);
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

#[cfg(test)]
mod survivor_tests {
    use super::*;

    /// What the GPU kernel returns for one row, without the cap.
    fn extract(logits: &[f32], cut: SurvivorCut) -> Vec<(u32, f32)> {
        let mut sorted = logits.to_vec();
        sorted.sort_by(|a, b| b.total_cmp(a));
        let keep = |v: f32| match cut {
            SurvivorCut::TopK(k) => v >= sorted[(k as usize).min(sorted.len()) - 1],
            SurvivorCut::MinP { inv_t, log_cut } => (v - sorted[0]) * inv_t >= log_cut,
        };
        (0u32..).zip(logits.iter().copied()).filter(|e| e.1.is_finite() && keep(e.1)).collect()
    }

    fn logits(rng: &mut Rng, n: usize, case: usize) -> Vec<f32> {
        let mut l: Vec<f32> = (0..n).map(|_| rng.next_f32() * 16.0 - 8.0).collect();
        match case % 4 {
            1 => l.iter_mut().for_each(|v| *v = v.round()), // ties across the cutoff
            2 => l.iter_mut().step_by(3).for_each(|v| *v = f32::NEG_INFINITY),
            3 => l.iter_mut().skip(5).for_each(|v| *v = f32::NEG_INFINITY),
            _ => {}
        }
        l
    }

    fn proposal(rng: &mut Rng, n: usize) -> (u32, SparseProposal) {
        let ids: Vec<u32> = (0..3).map(|_| (rng.next_u64() % n as u64) as u32).collect();
        let mut q = SparseProposal::default();
        ids.iter().zip([0.5, 0.3, 0.2]).for_each(|(&id, p)| assert!(q.push(id, p)));
        (ids[0], q)
    }

    #[test]
    fn cut_is_limited_to_unpenalized_unstructured_sampling() {
        let base = SamplingParams { temperature: 0.7, top_k: 20, ..Default::default() };
        assert_eq!(survivor_cut(&base, false), Some(SurvivorCut::TopK(20)));
        assert_eq!(survivor_cut(&base, true), None);
        let with = |f: &dyn Fn(&mut SamplingParams)| {
            let mut s = base.clone();
            f(&mut s);
            survivor_cut(&s, false)
        };
        assert_eq!(with(&|s| s.temperature = 0.0), None);
        assert_eq!(with(&|s| s.presence_penalty = 0.5), None);
        assert_eq!(with(&|s| s.repetition_penalty = 1.1), None);
        assert_eq!(with(&|s| s.top_k = 0), None);
        assert_eq!(with(&|s| s.top_k = 65), None);
        assert_eq!(with(&|s| s.top_k = 64), Some(SurvivorCut::TopK(64)));
        // A small top_k decides alone, since min_p applies to its softmax.
        assert_eq!(with(&|s| s.min_p = 0.1), Some(SurvivorCut::TopK(20)));
        for top_k in [0, 65] {
            let Some(SurvivorCut::MinP { inv_t, log_cut }) =
                with(&|s| (s.top_k, s.min_p) = (top_k, 0.1))
            else {
                panic!("min_p cutoff expected");
            };
            assert_eq!(inv_t, 1.0 / 0.7);
            assert!(log_cut < 0.1f32.ln() && log_cut > 0.1f32.ln() - 1e-4);
        }
        assert_eq!(with(&|s| (s.top_k, s.min_p) = (0, 1.5)), None);
    }

    /// With a `top_k` cutoff the survivors reproduce the dense path bit for bit: the same
    /// probabilities, tokens and random-number use for every kind of proposal.
    #[test]
    fn top_k_survivors_match_full_logits_bitwise() {
        let mut gen = Rng::from_seed(Some(7));
        for case in 0..600 {
            let n = 40 + case % 300;
            let sampling = SamplingParams {
                temperature: [0.3, 0.7, 1.0, 1.9][case % 4],
                top_k: [1, 5, 20, 64][case / 4 % 4],
                top_p: [1.0, 0.9, 0.4][case % 3],
                min_p: [0.0, 0.05][case / 2 % 2],
                seed: Some(case as u64),
                ..Default::default()
            };
            let l = logits(&mut gen, n, case / 7);
            let survivors = extract(&l, survivor_cut(&sampling, false).unwrap());
            let (mut cb_a, mut cb_b) = (|_: &[u32]| true, |_: &[u32]| true);
            let mut dense = Policy::new(&sampling, None, &mut cb_a);
            let mut sparse = Policy::new(&sampling, None, &mut cb_b);
            let (candidate, q) = proposal(&mut gen, n);
            for p in [None, Some((candidate, None)), Some((candidate, Some(&q)))] {
                let want = dense.select(n, &l, 0, p).unwrap();
                let got = sparse.select_survivors(n, &survivors, p).unwrap();
                assert_eq!(got, want, "case {case}");
                assert_eq!(sparse.rng.raw_state(), dense.rng.raw_state(), "case {case}");
            }
            let full = sampling.probs(&l, n, &TokenHistory::default(), &[]);
            let sparse_p = TargetProbs::Sparse { n, entries: &sparse.sparse }.to_dense();
            let bits = |p: &[f32]| p.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
            assert_eq!(bits(&sparse_p), bits(&full), "case {case}");
        }
    }

    /// With a `min_p` cutoff the support is the same and probabilities agree to FP32 rounding.
    #[test]
    fn min_p_survivors_match_full_logits_to_rounding() {
        let mut gen = Rng::from_seed(Some(11));
        for case in 0..600 {
            let n = 40 + case % 300;
            let sampling = SamplingParams {
                temperature: [0.3, 0.7, 1.0, 1.9][case % 4],
                top_k: [0, 100][case / 4 % 2],
                min_p: [0.02, 0.1, 0.5, 1.0][case / 8 % 4],
                seed: Some(case as u64),
                ..Default::default()
            };
            let l = logits(&mut gen, n, case / 7);
            let survivors = extract(&l, survivor_cut(&sampling, false).unwrap());
            let mut on_tokens = |_: &[u32]| true;
            let mut sparse = Policy::new(&sampling, None, &mut on_tokens);
            sparse.select_survivors(n, &survivors, None).unwrap();
            let full = sampling.probs(&l, n, &TokenHistory::default(), &[]);
            let got = TargetProbs::Sparse { n, entries: &sparse.sparse }.to_dense();
            // Sequential FP32 sums of the kept mass: at most one rounding per term.
            let tol = (survivors.len() + 4) as f32 * f32::EPSILON;
            for (i, (&a, &b)) in full.iter().zip(&got).enumerate() {
                assert_eq!(a > 0.0, b > 0.0, "case {case} token {i}: {a} vs {b}");
                assert!((a - b).abs() <= tol * a, "case {case} token {i}: {a} vs {b}");
            }
        }
    }
}

#[cfg(test)]
mod position_acceptance_tests {
    use super::*;

    #[test]
    fn records_accepted_prefix_and_live_positions() {
        let mut positions = PositionAcceptance::default();
        // Five proposed, first two accepted, rejected at position 2.
        positions.record(5, 2, 3);
        assert_eq!(positions.proposed_by_pos, [1, 1, 1, 1, 1, 0, 0]);
        assert_eq!(positions.accepted_by_pos, [1, 1, 0, 0, 0, 0, 0]);
        // Seven proposed, all accepted: every position survives.
        positions.record(7, 7, 7);
        assert_eq!(positions.proposed_by_pos, [2, 2, 2, 2, 2, 1, 1]);
        assert_eq!(positions.accepted_by_pos, [2, 2, 1, 1, 1, 1, 1]);
        // Rejected at the first position.
        positions.record(3, 0, 1);
        assert_eq!(positions.proposed_by_pos, [3, 3, 3, 2, 2, 1, 1]);
        assert_eq!(positions.accepted_by_pos, [2, 2, 1, 1, 1, 1, 1]);
        assert_eq!(positions.rate(0), Some(2.0 / 3.0));
        assert_eq!(positions.rate(6), Some(1.0));
        assert_eq!(positions.rate(DRAFT_POSITIONS), None);
        assert_eq!(positions.accepted(), 2 + 7);
        assert_eq!(positions.proposed(), 5 + 7 + 3);
    }

    #[test]
    fn stops_do_not_count_unexamined_positions() {
        let mut positions = PositionAcceptance::default();
        // EOS accepted at position 1 of a 5-token draft: positions 2..5 were
        // never compared, so they are neither proposed nor rejected.
        positions.record(5, 2, 2);
        assert_eq!(positions.proposed_by_pos, [1, 1, 0, 0, 0, 0, 0]);
        assert_eq!(positions.accepted_by_pos, [1, 1, 0, 0, 0, 0, 0]);
        // A step whose rows were not verified (no logits rows) records nothing.
        positions.record(4, 0, 0);
        assert_eq!(positions.proposed(), 2);
        assert_eq!(positions.rate(2), None);
        // Inconsistent inputs are clamped rather than overflowing the arrays.
        positions.record(2, 9, 9);
        assert_eq!(positions.proposed_by_pos, [2, 2, 0, 0, 0, 0, 0]);
        assert_eq!(positions.accepted_by_pos, [2, 2, 0, 0, 0, 0, 0]);
        positions.record(DRAFT_POSITIONS + 3, 0, 1);
        assert_eq!(positions.proposed_by_pos, [3, 3, 1, 1, 1, 1, 1]);
    }

    #[test]
    fn totals_match_the_step_loop_counters() {
        // (proposed, accepted, examined) as produced by the verify loops.
        let steps = [(5, 5, 5), (5, 1, 2), (7, 6, 7), (2, 2, 2), (4, 0, 1), (6, 3, 3)];
        let mut positions = PositionAcceptance::default();
        let (mut accepted, mut examined) = (0, 0);
        for (p, a, e) in steps {
            positions.record(p, a, e);
            accepted += a;
            examined += e;
        }
        assert_eq!(positions.accepted(), accepted);
        // Proposed counts the rows that were live, examined only those compared.
        assert!(positions.proposed() >= examined);
        // Survival is monotone: a chain cannot reach i + 1 without passing i.
        for pos in 1..DRAFT_POSITIONS {
            assert!(positions.accepted_by_pos[pos] <= positions.accepted_by_pos[pos - 1]);
            assert!(positions.proposed_by_pos[pos] <= positions.proposed_by_pos[pos - 1]);
        }
    }

    #[test]
    fn drafter_share_excludes_appended_lookup_rows() {
        // Five drafted rows, two appended: a rejection in the appended tail is
        // not a drafter miss, and appended matches are not drafter hits.
        assert_eq!(drafter_share(5, 6, 5), (5, 5));
        assert_eq!(drafter_share(7, 7, 5), (5, 5));
        // A rejection inside the drafted rows stays the drafter's.
        assert_eq!(drafter_share(2, 3, 5), (2, 3));
        // Nothing appended: unchanged.
        assert_eq!(drafter_share(4, 5, 7), (4, 5));
        assert_eq!(drafter_share(0, 0, 0), (0, 0));
    }
}

#[cfg(test)]
mod adaptive_draft_len_tests {
    use super::*;

    #[test]
    fn request_signal_matches_totals_until_the_horizon() {
        let mut len = AdaptiveDraftLen::new(0);
        let (mut accepted, mut examined) = (0, 0);
        // Below 2 * HORIZON examined rows the request signal is the exact total,
        // so short requests keep the policy they had before decay was added.
        while examined + 7 < 2 * AdaptiveDraftLen::HORIZON {
            len.note_request(6, 7);
            accepted += 6;
            examined += 7;
            assert_eq!(len.request(), (accepted, examined));
        }
    }

    #[test]
    fn request_signal_forgets_an_early_predictable_phase() {
        let mut len = AdaptiveDraftLen::new(0);
        // A long, predictable code/copy phase...
        for _ in 0..200 {
            len.note_request(7, 7);
            len.observe(7, 7);
        }
        assert_eq!(len.current(), 7);
        assert!(len.request().1 < 2 * AdaptiveDraftLen::HORIZON);
        let (a, e) = len.request();
        assert_eq!(draft_length(&len.controller, "qwen4_moe", false, a, e), 7);
        // ...then prose: the drafter accepts one of three per step.
        let mut shortened_after = None;
        for step in 0..400 {
            len.note_request(1, 2);
            len.observe(1, 2);
            let (a, e) = len.request();
            if len.decide("qwen4_moe", false, a, e) == 2 {
                shortened_after = Some(step);
                break;
            }
        }
        // With undecayed totals (1400 + 400 accepted of 1400 + 800) the request
        // would stay above 60% for all 400 steps and never shorten.
        let step = shortened_after.expect("prose phase shortens drafts");
        assert!(step < 300, "took {step} steps");
        // A short dip after the predictable phase still does not cut K.
        let mut dip = AdaptiveDraftLen::new(0);
        for _ in 0..200 {
            dip.note_request(7, 7);
            dip.observe(7, 7);
        }
        for _ in 0..8 {
            dip.note_request(1, 2);
            dip.observe(1, 2);
            let (a, e) = dip.request();
            assert_eq!(dip.decide("qwen4_moe", false, a, e), dip.current());
        }
    }

    #[test]
    fn fixed_draft_length_never_transitions() {
        let mut len = AdaptiveDraftLen::new(3);
        assert_eq!(len.current(), 3);
        assert_eq!(len.possible_ks(), vec![3]);
        for _ in 0..8 {
            len.observe(0, 1);
        }
        assert_eq!(len.current(), 3);
        assert_eq!(len.decide("qwen4_moe", false, 0, 8), 3);
        assert_eq!(len.switches(), 0);
        // Fixed mode has no adaptive acceptance window to read.
        assert_eq!(len.recent_accept(), None);
    }

    #[test]
    fn adaptive_draft_length_transitions_one_step_ahead() {
        let mut len = AdaptiveDraftLen::new(0);
        assert_eq!(len.current(), 5);
        assert_eq!(len.possible_ks(), vec![4, 5, 7]);
        assert_eq!(len.recent_accept(), None);

        // Four all-miss steps drop the rolling acceptance below 50%; the K used
        // by the *next* step shortens to 4, and the Qwen4 policy drafts 2.
        for _ in 0..4 {
            len.observe(0, 1);
        }
        assert_eq!(len.current(), 4);
        assert_eq!(len.decide("qwen4_moe", false, 0, 4), 2);
        assert!(len.recent_accept().is_some_and(|p| p < 0.50));

        // Sustained partial acceptance restores K to 5 for the next step.
        for _ in 0..8 {
            len.observe(3, 4);
        }
        assert_eq!(len.current(), 5);
        assert_eq!(len.decide("qwen4_moe", false, 12, 20), 5);

        // Sustained full acceptance grows K to 7 for the next step.
        for _ in 0..8 {
            len.observe(7, 7);
        }
        assert_eq!(len.current(), 7);
        assert_eq!(len.decide("qwen4_moe", false, 40, 60), 7);
        assert!(len.switches() >= 3);
    }

    #[test]
    fn adaptive_window_is_bounded_and_host_only() {
        let mut len = AdaptiveDraftLen::new(0);
        for _ in 0..(AdaptiveDraftLen::WINDOW + 1) {
            len.observe(1, 2);
        }
        assert_eq!(len.recent.len(), AdaptiveDraftLen::WINDOW);
        assert_eq!(len.recent_accept(), Some(0.5));
        // Only unstructured Qwen4 steps use the shortened K.
        for _ in 0..4 {
            len.observe(3, 5);
        }
        assert_eq!(len.decide("qwen4_moe", true, 12, 20), 5);
        assert_eq!(len.decide("other", false, 12, 20), 5);
        assert_eq!(len.decide("qwen4_moe", false, 12, 20), 2);
    }
}

#[cfg(test)]
mod lookup_extension_tests {
    use super::*;

    /// History: an anchored 4-token suffix `[10, 11, 12, 50]` whose continuation
    /// is `[1, 2, 3, 4, 20, 21, 22]`, then the suffix again so the live lookup
    /// (after the generated token is pushed) proposes that continuation.
    fn lookup() -> SuffixLookup {
        let history = [10, 11, 12, 50, 1, 2, 3, 4, 20, 21, 22, 10, 11, 12];
        let mut index = SuffixLookup::new(&history);
        index.push_tokens(&[50]);
        assert_eq!(index.propose(7), Some(&[1, 2, 3, 4, 20, 21, 22][..]));
        assert_eq!(index.propose_skip_drafter(7), None);
        index
    }

    #[test]
    fn appends_aligned_continuation_into_spare_verify_rows() {
        let draft = vec![50, 1, 2, 3, 4];
        let (extended, appended) = lookup_extend_draft(draft, Some(&lookup()), 7, false);
        assert_eq!(extended, vec![50, 1, 2, 3, 4, 20, 21, 22]);
        assert_eq!(appended, 3);
        assert!(extended.len() <= MAX_VERIFY_B);
    }

    #[test]
    fn no_append_when_lookup_skips_drafter_or_width_is_full() {
        let full = vec![50, 1, 2, 3, 4, 20, 21, 22];
        // High-confidence skip already replaced the drafter.
        assert_eq!(
            lookup_extend_draft(vec![50, 1], Some(&lookup()), 7, true),
            (vec![50, 1], 0)
        );
        // Draft already fills the verify width, and no lookup at all.
        assert_eq!(
            lookup_extend_draft(full.clone(), Some(&lookup()), 7, false),
            (full.clone(), 0)
        );
        assert_eq!(lookup_extend_draft(full.clone(), None, 7, false), (full, 0));
    }

    #[test]
    fn no_append_when_draft_and_continuation_disagree() {
        // The draft's third token (9) disagrees with the continuation's (3).
        let mismatched = vec![50, 1, 2, 9, 4];
        assert_eq!(
            lookup_extend_draft(mismatched.clone(), Some(&lookup()), 7, false),
            (mismatched, 0)
        );
    }

    #[test]
    fn greedy_skips_drafter_when_propose_exceeds_k_and_extends_at_or_below() {
        let index = lookup();
        let proposal = index.propose(7).expect("4-token suffix continuation");
        assert_eq!(proposal, &[1, 2, 3, 4, 20, 21, 22][..]);
        // This fixture is a short idiom, not a 10-token skip, so the drafter
        // skip has to come from `propose()`.
        assert_eq!(index.propose_skip_drafter(7), None);

        // Longer than k: replace the drafter with the lookup continuation.
        assert!(proposal.len() > 4);
        assert_eq!(lookup_replaces_drafter(&index, 7, 4, true), Some(proposal));
        let replaced: Vec<u32> = std::iter::once(50)
            .chain(proposal.iter().copied())
            .collect();
        // The replacement already fills the proposal, so A3 does not append.
        assert_eq!(
            lookup_extend_draft(replaced.clone(), Some(&index), 7, true),
            (replaced, 0)
        );

        // Not longer than k: keep the drafter. Sampled mode still takes equality.
        assert_eq!(
            lookup_replaces_drafter(&index, 7, proposal.len(), true),
            None
        );
        assert_eq!(
            lookup_replaces_drafter(&index, 7, proposal.len(), false),
            Some(proposal)
        );
        // With the drafter kept, A3 appends the continuation past an agreeing
        // prefix when spare verify rows remain.
        let (extended, appended) =
            lookup_extend_draft(vec![50, 1, 2, 3, 4], Some(&index), 7, false);
        assert_eq!(extended, vec![50, 1, 2, 3, 4, 20, 21, 22]);
        assert_eq!(appended, 3);
    }

    #[test]
    fn append_is_capped_by_the_remaining_verify_rows() {
        // max_draft = 5 leaves a single spare row (6 rows including anchor), so
        // only the first aligned tail token is appended, never the whole tail.
        let draft = vec![50, 1, 2, 3, 4];
        assert_eq!(
            lookup_extend_draft(draft, Some(&lookup()), 5, false),
            (vec![50, 1, 2, 3, 4, 20], 1)
        );
    }

    #[test]
    fn tree_extension_grafts_uncertain_branches_and_skips_confident_chains() {
        let confident = DraftTree {
            chain: vec![10, 11, 12, 13, 14, 15],
            alt: vec![21, 22, 23, 24, 25],
            alt_next: vec![Some(31), Some(32), Some(33), Some(34), None],
            margin: vec![4.0, 3.5, 5.0, 2.8, 3.1],
        };
        let (toks, parents) = extend_draft_tree(confident.chain.clone(), 5, &confident, 8, 32, 2.2);
        assert_eq!(toks, vec![10, 11, 12, 13, 14, 15]);
        assert!(parents.is_none());

        // Uncertain pos 0 (margin 0.4 <= 1.6): grafts alt[0] and its continuation alt_next[0].
        let uncertain_root = DraftTree {
            chain: vec![10, 11, 12, 13, 14, 15],
            alt: vec![21, 22, 23, 24, 25],
            alt_next: vec![Some(31), Some(32), Some(33), Some(34), None],
            margin: vec![0.4, 3.0, 4.0, 4.0, 4.0],
        };
        let (toks, parents) =
            extend_draft_tree(uncertain_root.chain.clone(), 5, &uncertain_root, 8, 32, 2.2);
        assert_eq!(toks, vec![10, 11, 12, 13, 14, 15, 21, 31]);
        assert_eq!(parents, Some(vec![-1, 0, 1, 2, 3, 4, 0, 6]));

        // Two close early uncertainties (pos 0 and pos 1): grafts both runner-up branches, pos 0 first.
        let two_forks = DraftTree {
            chain: vec![10, 11, 12, 13, 14, 15],
            alt: vec![21, 22, 23, 24, 25],
            alt_next: vec![Some(31), Some(32), Some(33), Some(34), None],
            margin: vec![0.8, 0.7, 4.0, 4.0, 4.0],
        };
        let (toks, parents) =
            extend_draft_tree(two_forks.chain.clone(), 5, &two_forks, 8, 32, 2.2);
        assert_eq!(toks, vec![10, 11, 12, 13, 14, 15, 21, 22]);
        assert_eq!(parents, Some(vec![-1, 0, 1, 2, 3, 4, 0, 1]));

        // Low-acceptance adaptive fallback (K = 2 < 5) stays linear to avoid extra MoE rows.
        let short = DraftTree {
            chain: vec![10, 11, 12],
            alt: vec![21, 22],
            alt_next: vec![Some(31), None],
            margin: vec![0.3, 0.4],
        };
        let (toks, parents) = extend_draft_tree(short.chain.clone(), 2, &short, 8, 32, 2.2);
        assert_eq!(toks, vec![10, 11, 12]);
        assert!(parents.is_none());
    }
}

#[cfg(test)]
mod xray_tests {
    use super::*;
    use crate::xray::{Report, Tracker};
    use std::sync::{atomic::AtomicUsize, Arc};
    use Source::{Dflash2, Lookup, Target};

    type Tokens = Vec<(u32, Source)>;

    /// The tokens, proposals and rejection of the pass over `draft` that emits `tokens`.
    fn trace(proposal: Proposal, tokens: &[u32]) -> (Tokens, usize, Option<u32>) {
        let tap = Tap::new(Arc::new(AtomicUsize::new(1)));
        let mut tracker = Tracker::new(tap.clone());
        let anchor = proposal.ids[0];
        tracker.token(anchor, anchor, &mut |_| {});
        tap.publish(|| proposal);
        let mut rounds = Vec::new();
        let mut report = |report| {
            if let Report::Round {
                tokens,
                proposed,
                rejected,
                ..
            } = report
            {
                rounds.push((tokens, proposed, rejected));
            }
        };
        tokens
            .iter()
            .for_each(|&token| tracker.token(token, token, &mut report));
        tracker.finish(&mut report);
        assert_eq!(rounds.len(), 1);
        rounds.pop().unwrap()
    }

    #[test]
    fn appended_and_grafted_rows_keep_their_sources() {
        // Two drafted rows, then two that the lookup appended (A3).
        let chain = |from_lookup| {
            Proposal::rows(&[1, 2, 3, 4, 5], None, |row| {
                row_source(row, 2, 2, from_lookup)
            })
        };
        assert_eq!(
            trace(chain(false), &[2, 3, 4, 9]),
            (
                vec![(2, Dflash2), (3, Dflash2), (4, Lookup), (9, Target)],
                4,
                Some(5)
            )
        );
        assert_eq!(
            trace(chain(true), &[2, 9]),
            (vec![(2, Lookup), (9, Target)], 4, Some(3))
        );
        assert_eq!(trace(chain(false), &[9]), (vec![(9, Target)], 4, Some(2)));
        // A tree branch after the appended row is the drafter's.
        let parents = [-1, 0, 1, 2, 0, 4];
        let tree = Proposal::rows(&[1, 2, 3, 4, 7, 8], Some(&parents), |row| {
            row_source(row, 2, 1, false)
        });
        assert_eq!(
            trace(tree, &[7, 8, 9]),
            (vec![(7, Dflash2), (8, Dflash2), (9, Target)], 5, None)
        );
    }

    #[test]
    fn proposals_reach_the_callback_only_while_watched() {
        let sampling = SamplingParams::default();
        for watchers in [0, 1] {
            let mut calls = Vec::new();
            let mut on_tokens = |ids: &[u32]| {
                calls.push(ids.to_vec());
                true
            };
            let mut policy = Policy::new(&sampling, None, &mut on_tokens);
            policy.tap = Tap::new(Arc::new(AtomicUsize::new(watchers)));
            policy.show_xray(|| {
                assert_eq!(watchers, 1);
                Proposal::plain(1)
            });
            assert!(policy.emit(5).unwrap());
            let expected: &[&[u32]] = if watchers == 1 { &[&[], &[5]] } else { &[&[5]] };
            assert_eq!(calls, expected);
        }
    }
}
