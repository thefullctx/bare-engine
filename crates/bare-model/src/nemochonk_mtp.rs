//! NemoChonk's built-in sequential MTP drafter on CUDA.
//!
//! One shortcut-MoE layer over a single residual stream. It borrows the target's embeddings and
//! LM head and brings its own sparse attention cache, BF16 keys and values plus an FP8 indexer.
//!
//! # Alignment
//!
//! The drafter is `MTP(tok[i + 1], h[i]) -> tok[i + 2]`, where `h[i]` is the target's hidden
//! state after token `i` (after its final norm). Cache row `i` belongs to that pair, so once the
//! target has consumed `n` tokens the drafter has `n - 1` rows: the pair of the last hidden state
//! still lacks its token. That token is the anchor the target just chose, and it opens the next
//! round:
//!
//! ```text
//! target consumed tok[0..n]        rows 0..n-1 synced
//! draft step 0   (anchor, h[n-1])  -> d1, m0     row n-1
//! draft step 1   (d1, m0)          -> d2, m1     row n
//! draft step 2   (d2, m1)          -> d3, m2     row n+1
//! target verifies [anchor, d1, d2, d3] and commits a of them
//! prefill_sync(committed tokens, their target hidden states)   rows 0..n-1+a synced
//! ```
//!
//! Drafted rows after step 0 come from the drafter's own hidden states `m`, so
//! [`NemoChonkMtpDrafter::prefill_sync`] drops them and writes the accepted pairs again from the
//! target's. A cache row depends only on its own pair, not on the attention or the experts, so
//! syncing a prompt costs a fusion and a projection per token.
//!
//! # Losslessness
//!
//! Drafts never decide a token. [`accepted_drafts`] keeps the drafts that the target would have
//! chosen greedily; [`verify_row`] samples exactly from the target's distribution. Whatever the
//! drafter's state, a wrong draft costs only time.
//!
//! When the target samples, so does the drafter: [`sample_topk_proposal`] draws each draft from
//! the drafter's 16 best tokens under the target's sampling parameters, and the engine accepts it
//! by speculative rejection sampling against that proposal. Without penalties the device does the
//! same arithmetic and draws with a generator that the host seeds, so the whole chain is one
//! launch. Penalties depend on the history, which is on the host, and so such a chain runs one
//! step at a time.

use std::path::Path;
use std::sync::Arc;

use crate::pca_head::PcaDraftHead;
use bare_cuda::nemochonk_kernels::{
    q4_head_bytes, DenseOut, DraftSampler, ARGMAX_SCRATCH_BYTES, DRAFT_SAMPLER_BYTES,
    TOPK16_OUT_BYTES, TOPK16_SCRATCH_BYTES,
};
use bare_cuda::pca_head::{Buffers, PcaKernels, Shape, RANK, SHORTLIST};
use bare_cuda::vmm::VmmSlabStats;
use bare_cuda::{
    copy_device_async, copy_from_device_on_stream, copy_to_device_sync, CudaContext, CudaDevice,
    CudaError, CudaStream, DeviceBuffer,
};
use bare_runtime::mem_guard::{HostMemInfo, MemoryGuard, MemoryGuardConfig};
use bare_runtime::vmm_budget::plan_vmm_startup;

use crate::nemochonk_cuda::{
    bf16_at, cuda, download_f32, plane_bytes, plane_rows_at, quantize, read_json, upload, Arena,
    CachePlanes, Config, CopyJob, Dsa, GraphSlot, Launch, Layers, LinearWeight, Loader, Moe,
    NemoChonkCudaEngine, Pass, QuantizeJob, Readout, Scratch, Store, EXACT_VERIFY_ROWS,
    PREFILL_ROWS,
};
use crate::sampling::{Rng, SamplingParams, TargetProbs, TokenHistory};

/// Most tokens per draft: a verify pass that equals decoding bit for bit also holds the anchor.
pub const MAX_DRAFT_DEPTH: usize = EXACT_VERIFY_ROWS - 1;

/// The distribution a draft was drawn from: distinct tokens and their probabilities.
pub type Proposal = Vec<(u32, f32)>;

/// How many leading drafts the target agrees with. `greedy[i]` is its choice after the anchor
/// and `drafts[..i]`, so `greedy[accepted]` is its own next token.
pub fn accepted_drafts(drafts: &[u32], greedy: &[u32]) -> usize {
    drafts
        .iter()
        .zip(greedy)
        .take_while(|(draft, choice)| draft == choice)
        .count()
}

/// The token after one verified row, distributed exactly as the target's `p`.
///
/// For drafts that were chosen, not sampled: a proposal with all its mass on one token. Speculative
/// rejection sampling (Leviathan et al., Chen et al.) then accepts the draft with probability
/// `p(draft)` and otherwise samples `p` without it. The caller goes on to the next row only if
/// this returns the draft.
pub fn verify_row(p: TargetProbs<'_>, draft: Option<u32>, rng: &mut Rng) -> u32 {
    match draft {
        Some(draft) => p.sample_fixed(draft, rng),
        None => p.sample(rng),
    }
}

/// Samples a draft from `candidates`, the drafter's best `(token, logit)` pairs, and returns it
/// with the distribution it was drawn from: `params` applied to the candidates alone, as
/// [`SamplingParams::probs`] applies them to a vocabulary. `pending` are the tokens after
/// `history`, here the drafts before this one.
///
/// The distribution lists distinct tokens, most likely first, with positive probabilities that
/// sum to one, and always holds the draft. If no candidate has a finite logit, all its mass is on
/// the first one, or on token 0 without candidates.
pub fn sample_topk_proposal(
    candidates: &[(u32, f32)],
    params: &SamplingParams,
    history: &TokenHistory,
    pending: &[u32],
    rng: &mut Rng,
) -> (u32, Proposal) {
    let penalized = |&(token, logit): &(u32, f32)| {
        if !params.has_penalties() {
            return (token, logit);
        }
        let (state, pending) = (history.state(token), pending.contains(&token));
        let mut v = logit;
        if (state > 0 || pending) && params.repetition_penalty != 1.0 {
            let by = params.repetition_penalty;
            v = if v > 0.0 { v / by } else { v * by };
        }
        if state == 2 || pending {
            v -= params.presence_penalty;
        }
        (token, v)
    };
    let finite = candidates.iter().filter(|c| c.1.is_finite());
    let mut kept: Vec<(u32, f32)> = finite.map(penalized).filter(|c| c.1.is_finite()).collect();
    // In token order, so that ties resolve as they do over the vocabulary.
    kept.sort_by(|a, b| a.0.cmp(&b.0).then(b.1.total_cmp(&a.1)));
    kept.dedup_by_key(|c| c.0);
    let Some(best) = kept
        .iter()
        .copied()
        .reduce(|a, b| if b.1 > a.1 { b } else { a })
    else {
        let draft = candidates.first().map_or(0, |c| c.0);
        return (draft, vec![(draft, 1.0)]);
    };

    let logits: Vec<f32> = kept.iter().map(|c| c.1).collect();
    // The penalties are applied already.
    let rest = SamplingParams {
        temperature: params.temperature,
        top_p: params.top_p,
        top_k: params.top_k,
        min_p: params.min_p,
        ..Default::default()
    };
    let probs = rest.probs(&logits, logits.len(), &TokenHistory::default(), &[]);
    let sum: f64 = probs.iter().map(|&p| f64::from(p)).sum();
    let mut q: Vec<(u32, f32)> = kept
        .iter()
        .zip(probs)
        .map(|(c, p)| (c.0, (f64::from(p) / sum) as f32))
        .filter(|e| e.1.is_finite() && e.1 > 0.0)
        .collect();
    if q.is_empty() {
        q.push((best.0, 1.0));
    }
    q.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));

    let mut left = f64::from(rng.next_f32());
    let mut draft = q[0].0;
    for &(token, p) in &q {
        draft = token;
        left -= f64::from(p);
        if left < 0.0 {
            break;
        }
    }
    (draft, q)
}

/// Whether the device can draw the proposals of `params`: they do not depend on the history, and
/// are numbers that the kernel treats as [`SamplingParams::probs`] does.
fn device_samples(params: &SamplingParams) -> bool {
    let p = params;
    let finite = [p.temperature, p.top_p, p.min_p]
        .iter()
        .all(|v| v.is_finite());
    !p.has_penalties() && finite && p.min_p <= 1.0
}

/// The drafts and proposals of a fused sampled chain of `depth`, from the start of its output:
/// `[MAX_DRAFT_DEPTH]` drafts, then 16 entries per step. Entries without mass are padding.
fn sampled_chain(bytes: &[u8], depth: usize) -> (Vec<u32>, Vec<Proposal>) {
    let (drafts, proposals) = bytes.split_at(MAX_DRAFT_DEPTH * 8);
    let drafts = drafts.as_chunks::<8>().0[..depth].iter();
    let proposals = proposals.as_chunks().0[..depth].iter();
    (
        drafts
            .map(|d| u32::from_le_bytes([d[0], d[1], d[2], d[3]]))
            .collect(),
        proposals
            .map(|q| {
                topk16_entries(q)
                    .into_iter()
                    .take_while(|e| e.1 > 0.0)
                    .collect()
            })
            .collect(),
    )
}

/// The drafter's own tensors.
struct Weights {
    norm_e: u64,
    norm_h: u64,
    linear: LinearWeight,
    attention_norm: u64,
    shortcut_norm: u64,
    ffn_norm: u64,
    dsa: Dsa,
    moe: Moe,
    norm: u64,
}

impl Weights {
    fn load(l: &mut Loader, c: &Config) -> Result<Self, String> {
        let (top, layer) = ([String::new()], ["mtp_layers.0.".to_string()]);
        let norm = |l: &mut Loader, at: &[String], name: &str| {
            l.floats(at, &[(&format!("{name}.weight"), &[c.dim])])
        };
        Ok(Self {
            norm_e: norm(l, &top, "mtp_norm_e")?,
            norm_h: norm(l, &top, "mtp_norm_h")?,
            linear: l.trunk_matrix(&top, 2 * c.dim, &[("mtp_linear", c.dim)])?,
            attention_norm: norm(l, &layer, "attention_norm")?,
            shortcut_norm: norm(l, &layer, "shortcut_moe_pre_norm")?,
            ffn_norm: norm(l, &layer, "ffn_norm")?,
            dsa: Dsa::load(l, &layer, 0, c)?,
            moe: Moe::load(l, &layer, c)?,
            norm: norm(l, &top, "mtp_norm")?,
        })
    }
}

/// Activations and inputs outside the shared layers. `rows` is up to [`PREFILL_ROWS`].
struct Io {
    /// `[rows]` u32.
    tokens: u64,
    /// `[MAX_DRAFT_DEPTH]` i32: the position of each draft step.
    pos: u64,
    /// `[rows, 2 dim]`: normalized embedding and hidden state.
    fused: u64,
    /// `[rows, dim]`: the residual stream.
    residual: u64,
    /// `[rows, dim]`.
    attention_in: u64,
    /// `[rows, ld_cached]`: key, value and indexer key.
    cached: u64,
    ld_cached: usize,
    /// `[rows, index_dim]`.
    index_k: u64,
    /// `[dim]`: the target hidden state that starts a draft.
    hidden_in: u64,
    /// `[MAX_DRAFT_DEPTH]` of `{ i32 id, f32 max }`, or `{ u32 id, f32 p }` in a sampled chain.
    drafts: u64,
    /// `[MAX_DRAFT_DEPTH, 16]` of `{ u32 id, f32 p }`, right after `drafts`: what each draft of a
    /// fused sampled chain was drawn from.
    proposals: u64,
    /// One [`DraftSampler`].
    sampler: u64,
    /// `[dim]`: the target's hidden state after the last synced token; zero if unknown.
    carry: u64,
    argmax_scratch: u64,
    topk16_scratch: u64,
    /// `[16]` of `{ u32 id, f32 logit }`: the best tokens of the last sampled step.
    topk16_out: u64,
}

struct Parts {
    weights: Arena,
    copies: Vec<CopyJob>,
    quantize: Vec<QuantizeJob>,
    /// Starts zeroed: the carry and the argmax scratch.
    state: Arena,
    scratch: Arena,
    w: Weights,
    s: Scratch,
    io: Io,
}

impl Parts {
    /// With `dry`, checks every tensor and measures the arenas without touching the device.
    fn build(
        store: &Store,
        c: &Config,
        max_seq_len: usize,
        fp8_trunk: bool,
        dry: bool,
    ) -> Result<Self, String> {
        let mut l = Loader::new(store, (fp8_trunk, false), dry);
        let w = Weights::load(&mut l, c)?;
        let (mut state, mut a) = (Arena::new(dry), Arena::new(dry));
        let rows = PREFILL_ROWS.min(max_seq_len);
        let ld_cached = (2 * c.head_dim + c.index_dim).next_multiple_of(8);
        // In one piece, so that a chain is one copy.
        let drafts = a.alloc(MAX_DRAFT_DEPTH * (8 + TOPK16_OUT_BYTES))?;
        Ok(Self {
            io: Io {
                tokens: a.alloc(rows * 4)?,
                pos: a.alloc(MAX_DRAFT_DEPTH * 4)?,
                fused: a.alloc(rows * 2 * c.dim * 2)?,
                residual: a.alloc(rows * c.dim * 2)?,
                attention_in: a.alloc(rows * c.dim * 2)?,
                cached: a.alloc(rows * ld_cached * 2)?,
                ld_cached,
                index_k: a.alloc(rows * c.index_dim * 2)?,
                hidden_in: a.alloc(c.dim * 2)?,
                drafts,
                proposals: drafts + 8 * MAX_DRAFT_DEPTH as u64,
                sampler: a.alloc(DRAFT_SAMPLER_BYTES)?,
                topk16_scratch: a.alloc(TOPK16_SCRATCH_BYTES)?,
                topk16_out: a.alloc(TOPK16_OUT_BYTES)?,
                carry: state.alloc(c.dim * 2)?,
                argmax_scratch: state.alloc(ARGMAX_SCRATCH_BYTES)?,
            },
            s: Scratch::new(&mut a, c, 1, max_seq_len)?,
            weights: l.arena,
            copies: l.copies,
            quantize: l.quantize,
            state,
            scratch: a,
            w,
        })
    }

    fn bytes(&self) -> u64 {
        self.weights.bytes + self.state.bytes + self.scratch.bytes
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Builtin {
    Full,
    Q4,
    Pca(Shape),
}

fn select_head(
    vocab: usize,
    dim: usize,
    full: bool,
    q4: Option<&str>,
    pca: Option<&str>,
) -> Builtin {
    if full {
        return Builtin::Full;
    }
    if pca != Some("0") && q4 != Some("1") {
        if let Ok(shape) = Shape::new(vocab, dim, RANK, SHORTLIST) {
            return Builtin::Pca(shape);
        }
    }
    Builtin::Q4
}

fn builtin(vocab: usize, dim: usize) -> Builtin {
    let flag = |name| std::env::var(format!("BARE_NEMOCHONK_{name}_MTP_HEAD")).ok();
    select_head(
        vocab,
        dim,
        flag("FULL").as_deref() == Some("1"),
        flag("Q4").as_deref(),
        flag("PCA").as_deref(),
    )
}

/// Compatibility slot for the engine's built-in draft head. The CLI routes
/// its default here. Explicit Full and Shortlist bypass this slot entirely.
pub struct Q4DraftHead {
    storage: BuiltinStorage,
    vocab: usize,
    dim: usize,
}

enum BuiltinStorage {
    Packed {
        packed: DeviceBuffer,
        scales: DeviceBuffer,
    },
    Pca(PcaDraftHead),
}

impl Q4DraftHead {
    pub fn vocab(&self) -> usize {
        self.vocab
    }

    pub fn dim(&self) -> usize {
        self.dim
    }

    /// The dynamic shortlist when this slot holds PCA instead of packed Q4.
    pub fn pca(&self) -> Option<&PcaDraftHead> {
        match &self.storage {
            BuiltinStorage::Pca(h) => Some(h),
            BuiltinStorage::Packed { .. } => None,
        }
    }

    /// [vocab, dim / 2] Q4, or zero when this slot holds PCA.
    pub fn packed_ptr(&self) -> u64 {
        match &self.storage {
            BuiltinStorage::Packed { packed, .. } => packed.as_device_ptr(),
            BuiltinStorage::Pca(_) => 0,
        }
    }

    /// [vocab, dim / 32] BF16, or zero when this slot holds PCA.
    pub fn scales_ptr(&self) -> u64 {
        match &self.storage {
            BuiltinStorage::Packed { scales, .. } => scales.as_device_ptr(),
            BuiltinStorage::Pca(_) => 0,
        }
    }

    pub fn bytes(&self) -> usize {
        match &self.storage {
            BuiltinStorage::Packed { packed, scales } => packed.len_bytes() + scales.len_bytes(),
            BuiltinStorage::Pca(h) => h.bytes(),
        }
    }
}

/// The LM head that chooses drafts.
#[derive(Clone, Copy)]
pub enum DraftHeadRef<'a> {
    /// The target's own BF16 head.
    Full,
    /// Its rows of these tokens, from [`NemoChonkMtpDrafter::upload_shortlist`].
    Shortlist(&'a DeviceBuffer),
    /// Dynamic PCA shortlist followed by exact BF16 rescoring.
    Pca(&'a PcaDraftHead),
    /// The engine's built-in head (packed Q4 or PCA).
    Q4(&'a Q4DraftHead),
}

/// A [`DraftHeadRef`] as the device addresses that a captured graph holds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum DraftHeadKey {
    Full,
    /// Token ids and their number.
    Shortlist(u64, usize),
    /// Packed weights and scales.
    Q4(u64, u64),
    Pca(Buffers),
}

impl From<DraftHeadRef<'_>> for DraftHeadKey {
    fn from(head: DraftHeadRef<'_>) -> Self {
        match head {
            DraftHeadRef::Full => Self::Full,
            DraftHeadRef::Shortlist(ids) => {
                Self::Shortlist(ids.as_device_ptr(), ids.len_bytes() / 4)
            }
            DraftHeadRef::Pca(head) => Self::Pca(head.buffers()),
            DraftHeadRef::Q4(head) => match head.pca() {
                Some(pca) => Self::Pca(pca.buffers()),
                None => Self::Q4(head.packed_ptr(), head.scales_ptr()),
            },
        }
    }
}

fn empty_graphs() -> Vec<[GraphSlot; 2]> {
    (0..MAX_DRAFT_DEPTH)
        .map(|_| [GraphSlot::Empty, GraphSlot::Empty])
        .collect()
}

fn empty_step_graphs() -> [[GraphSlot; 2]; 2] {
    std::array::from_fn(|_| [GraphSlot::Empty, GraphSlot::Empty])
}

/// The launches of the drafter, apart from its sequence state so that graphs can borrow both.
struct Net {
    pca: PcaKernels,
    layers: Layers,
    w: Weights,
    io: Io,
    embeddings: u64,
    output: u64,
}

impl Net {
    /// Residual stream of `rows` pairs from row `row0`: `residual = linear([e | h])`.
    fn fuse(&self, (row0, rows): (usize, usize), tokens: u64, hiddens: u64) -> Launch {
        let (l, w, io) = (&self.layers, &self.w, &self.io);
        let dim = l.cfg.dim;
        let fused = bf16_at(io.fused, row0 * 2 * dim);
        l.kernels.mtp_concat_norm(
            &l.stream,
            tokens,
            self.embeddings,
            hiddens,
            (w.norm_e, w.norm_h),
            fused,
            rows,
            dim,
            l.cfg.eps,
        )
    }

    fn norm(&self, rows: usize, weight: u64, out: u64) -> Launch {
        let (l, dim) = (&self.layers, self.layers.cfg.dim);
        let (x, y) = ((self.io.residual, dim), (out, dim));
        l.kernels
            .rmsnorm(&l.stream, x, weight, y, rows, dim, l.cfg.eps)
    }

    fn project(&self, rows: usize) -> Launch {
        let (l, io, dim) = (&self.layers, &self.io, self.layers.cfg.dim);
        let shape = (dim, 2 * dim);
        l.dense(
            rows,
            io.fused,
            self.w.linear,
            shape,
            io.residual,
            DenseOut::Bf16,
        )
    }

    /// One draft step after the pair `(token, hidden)`, whose position is at `pos`: leaves the
    /// next hidden state in `s.hidden` and the logits in `s.logits`. Returns the ids of the
    /// logits' tokens, 0 for the whole vocabulary, and their number.
    fn step(
        &self,
        (token, hidden): (u64, u64),
        pos: u64,
        (keys, sparse): (usize, bool),
        head: DraftHeadKey,
    ) -> Result<(u64, usize), CudaError> {
        let (l, w, io) = (&self.layers, &self.w, &self.io);
        let (k, st, c, s) = (&l.kernels, &l.stream, &l.cfg, &l.s);
        let add = |update, norm, out| {
            k.mtp_single_add_rmsnorm(st, io.residual, update, norm, out, 1, c.dim, c.eps)
        };
        self.fuse((0, 1), token, hidden)?;
        self.project(1)?;
        self.norm(1, w.shortcut_norm, s.shortcut_in)?;
        self.norm(1, w.attention_norm, s.mixer_in)?;
        let pass = Pass {
            rows: 1,
            pos,
            keys,
            sparse,
            readout: Readout::Nothing,
        };
        l.dsa(&w.dsa, pass)?;
        add((s.mixer_out, 0), w.ffn_norm, s.ffn_in)?;
        l.routed(&w.moe, 1)?;
        l.mlp(&w.moe.shared, 1)?;
        add((s.routed, s.ffn_out), w.norm, s.hidden)?;
        Ok(match head {
            DraftHeadKey::Pca(buffers) => {
                PcaDraftHead::score(&self.pca, k, st, buffers, s.hidden, self.output, s.logits)?
            }
            DraftHeadKey::Shortlist(ids, n) => {
                k.lm_head_shortlist(st, s.hidden, self.output, ids, s.logits, n, c.dim)?;
                (ids, n)
            }
            DraftHeadKey::Q4(packed, scales) => {
                k.lm_head_q4(st, s.hidden, packed, scales, s.logits, c.vocab, c.dim)?;
                (0, c.vocab)
            }
            DraftHeadKey::Full => {
                let shape = (c.vocab, c.dim);
                l.dense(1, s.hidden, self.output, shape, s.logits, DenseOut::F32)?;
                (0, c.vocab)
            }
        })
    }

    /// `depth` chained steps. Depends only on its arguments, so it can be captured.
    fn draft(&self, depth: usize, keys: usize, sparse: bool, head: DraftHeadKey) -> Launch {
        let (l, scratch) = (&self.layers, self.io.argmax_scratch);
        self.chain(depth, (keys, sparse), head, |_, (ids, n), draft| {
            l.kernels
                .argmax_mapped(&l.stream, l.s.logits, n, ids, scratch, draft)
        })
    }

    /// [`Self::draft`] that draws each token with the sampler at `io.sampler`, and writes what
    /// from to `io.proposals`.
    fn draft_sampled(&self, depth: usize, keys: usize, sparse: bool, head: DraftHeadKey) -> Launch {
        let (l, io) = (&self.layers, &self.io);
        let (k, st, best) = (&l.kernels, &l.stream, io.topk16_out);
        self.chain(depth, (keys, sparse), head, |step, (ids, n), draft| {
            k.topk16_mapped(st, l.s.logits, n, ids, io.topk16_scratch, best)?;
            let proposal = io.proposals + (step * TOPK16_OUT_BYTES) as u64;
            k.mtp_sample(st, best, io.sampler, step, proposal, draft)
        })
    }

    /// `depth` steps, each from the token before it. `choose` gets the step, what
    /// [`Self::step`] returned, and where to write the token.
    fn chain(
        &self,
        depth: usize,
        (keys, sparse): (usize, bool),
        head: DraftHeadKey,
        choose: impl Fn(usize, (u64, usize), u64) -> Launch,
    ) -> Launch {
        let (l, io) = (&self.layers, &self.io);
        let draft = |step: usize| io.drafts + 8 * step as u64;
        for step in 0..depth {
            let from = match step {
                0 => (io.tokens, io.hidden_in),
                _ => (draft(step - 1), l.s.hidden),
            };
            let pos = io.pos + 4 * step as u64;
            let logits = self.step(from, pos, (keys, sparse), head)?;
            choose(step, logits, draft(step))?;
        }
        Ok(())
    }

    /// One step of a sampled chain, from the token and the position that the host wrote to the
    /// start of `io.tokens` and `io.pos`, to `io.topk16_out`. The first step of a chain reads
    /// `io.hidden_in`, the others the hidden state of the step before. Can be captured like
    /// [`Self::draft`].
    fn sampled_step(&self, first: bool, keys: usize, sparse: bool, head: DraftHeadKey) -> Launch {
        let (l, io) = (&self.layers, &self.io);
        let hidden = if first { io.hidden_in } else { l.s.hidden };
        let (ids, n) = self.step((io.tokens, hidden), io.pos, (keys, sparse), head)?;
        let (logits, scratch) = (l.s.logits, io.topk16_scratch);
        l.kernels
            .topk16_mapped(&l.stream, logits, n, ids, scratch, io.topk16_out)
    }

    /// Writes the cache rows of `rows` pairs whose fusion inputs are ready.
    fn write_cache(&self, rows: usize) -> Launch {
        let (l, w, io) = (&self.layers, &self.w, &self.io);
        let (k, st, c) = (&l.kernels, &l.stream, &l.cfg);
        self.project(rows)?;
        self.norm(rows, w.attention_norm, io.attention_in)?;
        // The outputs of the joint projection between the queries and the indexer weights.
        let (from, ld) = (c.query_dim(), io.ld_cached);
        let cached = from..from + 2 * c.head_dim + c.index_dim;
        l.project_dsa(&w.dsa, cached, io.attention_in, (io.cached, ld), rows)?;
        let values = bf16_at(io.cached, c.head_dim);
        let index_keys = bf16_at(values, c.head_dim);
        l.write_kv((io.cached, values, ld), w.dsa.cache, io.pos, rows)?;
        let (weight, bias) = w.dsa.k_norm;
        let normed = (io.index_k, c.index_dim);
        let from = (index_keys, ld);
        k.layernorm(
            st,
            from,
            weight,
            bias,
            normed,
            rows,
            c.index_dim,
            c.index_eps,
        )?;
        let [_, index] = l.caches[w.dsa.cache];
        k.indexer_k_write(st, normed, index, io.pos, rows, c.index_dim)
    }
}

/// NemoChonk's MTP drafter, bound to one target engine's weights.
pub struct NemoChonkMtpDrafter {
    // Fields drop in this order: graphs, then the memory they use, then the context.
    /// By depth, minus one: every key attended, and top-k selected.
    graphs: Vec<[GraphSlot; 2]>,
    /// The head the graphs were captured with.
    graph_head: DraftHeadKey,
    /// Whole sampled chains, like `graphs`, and the head they were captured with.
    sampled_graphs: Vec<[GraphSlot; 2]>,
    sampled_graph_head: DraftHeadKey,
    /// Single steps of sampled chains: `[later, first][dense, sparse]`.
    step_graphs: [[GraphSlot; 2]; 2],
    /// The head the step graphs were captured with. Kept apart from `graph_head`, so that
    /// neither kind of draft leaves the other with graphs of an older head.
    step_graph_head: DraftHeadKey,
    direct_head: Option<Q4DraftHead>,
    net: Net,
    planes: CachePlanes,
    state: Arena,
    _scratch: Arena,
    _weights: Arena,
    _target: Arc<Arena>,
    ctx: CudaContext,
    depth: usize,
    max_seq_len: usize,
    shrink: bool,
    use_graph: bool,
    /// Tokens of the target's sequence it has been shown.
    seen: usize,
    /// Cache rows, drafted ones included.
    pos: usize,
    /// A pass failed.
    broken: bool,
}

impl NemoChonkMtpDrafter {
    /// Resident device memory including the default built-in head, without touching the device. `paged` caches
    /// are not counted: they grow with the sequence. `fp8_trunk` is the target's.
    pub fn planned_bytes(
        model_dir: &Path,
        max_seq_len: usize,
        paged: bool,
        fp8_trunk: bool,
    ) -> Result<u64, String> {
        let (cfg, _) = Config::parse_mtp(&read_json(&model_dir.join("params.json"))?)?;
        let store = Store::open(model_dir)?;
        let parts = Parts::build(&store, &cfg, max_seq_len, fp8_trunk, true)?;
        let planes = plane_bytes(cfg.cache_row_bytes(), 1, max_seq_len);
        let eager = if paged { 0 } else { planes.iter().sum() };
        let head = match builtin(cfg.vocab, cfg.dim) {
            Builtin::Full => 0,
            Builtin::Pca(shape) => shape.bytes(),
            Builtin::Q4 => {
                let (w, s) = q4_head_bytes(cfg.vocab, cfg.dim);
                w + s
            }
        };
        Ok(parts.bytes() + eager as u64 + head as u64)
    }

    /// Loads the drafter of the checkpoint `target` came from. It keeps the target's weights
    /// alive and follows its context length, cache paging, graph, and FP8 trunk options.
    pub fn load(model_dir: &Path, target: &NemoChonkCudaEngine) -> Result<Self, String> {
        let share = target.share();
        let max_seq_len = share.max_seq_len;
        let (cfg, depth) = Config::parse_mtp(&read_json(&model_dir.join("params.json"))?)?;
        if (cfg.dim, cfg.vocab) != (target.dim(), target.vocab_size()) {
            return Err("the MTP drafter and the target are from different models".into());
        }
        let planned = Self::planned_bytes(
            model_dir,
            max_seq_len,
            share.tracker.is_some(),
            share.fp8_trunk,
        )?;
        check_budget(planned, "NemoChonk MTP")?;

        let device = CudaDevice::get(0).map_err(cuda)?;
        let ctx = CudaContext::primary(&device).map_err(cuda)?;
        ctx.set_current().map_err(cuda)?;
        let stream = CudaStream::new().map_err(cuda)?;
        let store = Store::open(model_dir)?;
        let mut parts = Parts::build(&store, &cfg, max_seq_len, share.fp8_trunk, false)?;
        upload(&store, std::mem::take(&mut parts.copies), &ctx)?;
        quantize(&store, &parts.quantize, &share.kernels, &stream, &ctx)?;
        parts.state.zero(&stream)?;
        stream.synchronize().map_err(cuda)?;
        let planes = plane_bytes(cfg.cache_row_bytes(), 1, max_seq_len);
        let planes = CachePlanes::new(planes, share.tracker)?;
        Ok(Self {
            graphs: empty_graphs(),
            graph_head: DraftHeadKey::Full,
            sampled_graphs: empty_graphs(),
            sampled_graph_head: DraftHeadKey::Full,
            step_graphs: empty_step_graphs(),
            step_graph_head: DraftHeadKey::Full,
            direct_head: None,
            net: Net {
                pca: PcaKernels::load().map_err(cuda)?,
                layers: Layers {
                    kernels: share.kernels,
                    stream,
                    cfg,
                    s: parts.s,
                    fast_indexer: share.fast_indexer,
                    caches: planes.ptrs().as_chunks().0.to_vec(),
                },
                w: parts.w,
                io: parts.io,
                embeddings: share.embeddings,
                output: share.output,
            },
            planes,
            state: parts.state,
            _scratch: parts.scratch,
            _weights: parts.weights,
            _target: share.weights,
            ctx,
            depth,
            max_seq_len,
            shrink: share.shrink,
            use_graph: share.use_graph,
            seen: 0,
            pos: 0,
            broken: false,
        })
    }

    /// Tokens per draft the checkpoint was trained for.
    pub fn trained_depth(&self) -> usize {
        self.depth
    }

    /// Cache rows, including those of drafts that were not rewound.
    pub fn pos(&self) -> usize {
        self.pos
    }

    /// Cache rows that hold pairs of the target's sequence.
    pub fn synced_pos(&self) -> usize {
        self.seen.saturating_sub(1)
    }

    pub fn vmm_stats(&self) -> VmmSlabStats {
        self.planes.stats()
    }

    /// Hidden state after the last draft step, `[dim]` BF16. Feeds the step after it.
    pub fn last_hidden_device_ptr(&self) -> u64 {
        self.net.layers.s.hidden
    }

    /// FP32 logits of the last draft step over the whole vocabulary, approximate after a draft
    /// from a Q4 head. Only the first k entries apply after a static or PCA shortlist.
    pub fn logits(&self) -> Result<Vec<f32>, String> {
        self.ctx.set_current().map_err(cuda)?;
        let l = &self.net.layers;
        download_f32(l.s.logits, l.cfg.vocab, &l.stream)
    }

    /// Uploads a shortlist for [`Self::draft_chain`]. Tokens must ascend.
    pub fn upload_shortlist(&self, ids: &[u32]) -> Result<DeviceBuffer, String> {
        check_shortlist(ids, self.net.layers.cfg.vocab)?;
        self.ctx.set_current().map_err(cuda)?;
        let buffer = DeviceBuffer::alloc(ids.len() * 4).map_err(cuda)?;
        let bytes: Vec<u8> = ids.iter().flat_map(|id| id.to_le_bytes()).collect();
        copy_to_device_sync(buffer.as_device_ptr(), &bytes).map_err(cuda)?;
        Ok(buffer)
    }

    /// Legacy engine entry point for the built-in head. Q4=1 forces packed Q4.
    pub fn build_q4_head(&self) -> Result<Q4DraftHead, String> {
        let c = &self.net.layers.cfg;
        if let Builtin::Pca(shape) = builtin(c.vocab, c.dim) {
            return Ok(Q4DraftHead {
                storage: BuiltinStorage::Pca(self.build_pca_head(shape)?),
                vocab: c.vocab,
                dim: c.dim,
            });
        }
        self.build_full_q4_head()
    }

    pub fn build_pca_head(&self, shape: Shape) -> Result<PcaDraftHead, String> {
        let l = &self.net.layers;
        if (shape.vocab(), shape.dim()) != (l.cfg.vocab, l.cfg.dim) {
            return Err("PCA shape differs from target".into());
        }
        self.ctx.set_current().map_err(cuda)?;
        PcaDraftHead::build_guarded(&self.net.pca, &l.stream, self.net.output, shape, |bytes| {
            check_budget(bytes as u64, "NemoChonk PCA draft head")
        })
    }

    /// Quantizes the target's LM head on the GPU, for [`DraftHeadRef::Q4`]. The target's own
    /// head is only read.
    pub fn build_full_q4_head(&self) -> Result<Q4DraftHead, String> {
        let l = &self.net.layers;
        let (vocab, dim) = (l.cfg.vocab, l.cfg.dim);
        if !dim.is_multiple_of(32) {
            return Err(format!("a Q4 draft head needs dim {dim} in steps of 32"));
        }
        let (packed, scales) = q4_head_bytes(vocab, dim);
        check_budget((packed + scales) as u64, "NemoChonk Q4 draft head")?;
        self.ctx.set_current().map_err(cuda)?;
        let head = Q4DraftHead {
            storage: BuiltinStorage::Packed {
                packed: DeviceBuffer::alloc(packed).map_err(cuda)?,
                scales: DeviceBuffer::alloc(scales).map_err(cuda)?,
            },
            vocab,
            dim,
        };
        let (packed, scales) = (head.packed_ptr(), head.scales_ptr());
        l.kernels
            .quantize_lm_head_q4(&l.stream, self.net.output, packed, scales, vocab, dim)
            .map_err(cuda)?;
        l.stream.synchronize().map_err(cuda)?;
        Ok(head)
    }

    /// Drafts `depth` tokens after `anchor_token`, which the target chose from the hidden state
    /// at `target_hidden_ptr` (`[dim]` BF16 on the device), and appends `depth` cache rows.
    ///
    /// `shortlist_ids`, from [`Self::upload_shortlist`], limits the drafts to those tokens and
    /// the LM head to their rows.
    pub fn draft_chain(
        &mut self,
        anchor_token: u32,
        target_hidden_ptr: u64,
        depth: usize,
        shortlist_ids: Option<&DeviceBuffer>,
    ) -> Result<Vec<u32>, String> {
        let c = &self.net.layers.cfg;
        if shortlist_ids.is_some() || builtin(c.vocab, c.dim) == Builtin::Full {
            let head = shortlist_ids.map_or(DraftHeadRef::Full, DraftHeadRef::Shortlist);
            return self.draft_chain_with_head(anchor_token, target_hidden_ptr, depth, head);
        }
        let head = match self.direct_head.take() {
            Some(h) => h,
            None => self.build_q4_head()?,
        };
        let result = self.draft_chain_with_head(
            anchor_token,
            target_hidden_ptr,
            depth,
            head.pca()
                .map_or(DraftHeadRef::Q4(&head), DraftHeadRef::Pca),
        );
        self.direct_head = Some(head);
        result
    }

    /// Checks a chain of `depth` after `anchor` and backs its cache rows.
    fn begin_chain(
        &mut self,
        anchor: u32,
        depth: usize,
        head: DraftHeadRef<'_>,
    ) -> Result<DraftHeadKey, String> {
        self.check(&[anchor])?;
        let c = &self.net.layers.cfg;
        let shape = match head {
            DraftHeadRef::Pca(h) => (h.shape().vocab(), h.shape().dim()),
            DraftHeadRef::Q4(h) => (h.vocab(), h.dim()),
            _ => (c.vocab, c.dim),
        };
        if shape != (c.vocab, c.dim) {
            return Err("draft head dimensions differ from target".into());
        }
        if depth == 0 || depth > MAX_DRAFT_DEPTH {
            return Err(format!(
                "a draft has 1..={MAX_DRAFT_DEPTH} tokens, not {depth}"
            ));
        }
        self.map_rows(self.pos + depth)?;
        Ok(DraftHeadKey::from(head))
    }

    /// [`Self::draft_chain`] with any LM head.
    pub fn draft_chain_with_head(
        &mut self,
        anchor_token: u32,
        target_hidden_ptr: u64,
        depth: usize,
        head: DraftHeadRef<'_>,
    ) -> Result<Vec<u32>, String> {
        let head = self.begin_chain(anchor_token, depth, head)?;
        if head != self.graph_head {
            self.graphs = empty_graphs();
            self.graph_head = head;
        }
        self.broken = true;
        let end = self.pos + depth;
        let enqueued = self.enqueue_draft(anchor_token, target_hidden_ptr, depth, head, false);
        let stream = &self.net.layers.stream;
        stream.synchronize().map_err(cuda).and(enqueued)?;
        let mut bytes = vec![0u8; depth * 8];
        copy_from_device_on_stream(&mut bytes, self.net.io.drafts, stream).map_err(cuda)?;
        self.broken = false;
        self.pos = end;
        let drafts = bytes.as_chunks::<8>().0.iter();
        Ok(drafts
            .map(|d| u32::from_le_bytes([d[0], d[1], d[2], d[3]]))
            .collect())
    }

    fn enqueue_draft(
        &mut self,
        anchor: u32,
        hidden: u64,
        depth: usize,
        head: DraftHeadKey,
        sampled: bool,
    ) -> Result<(), String> {
        let (net, end) = (&self.net, self.pos + depth);
        let (st, c) = (&net.layers.stream, &net.layers.cfg);
        let pos: Vec<u8> = (self.pos..end)
            .flat_map(|p| (p as i32).to_le_bytes())
            .collect();
        copy_to_device_sync(net.io.tokens, &anchor.to_le_bytes()).map_err(cuda)?;
        copy_to_device_sync(net.io.pos, &pos).map_err(cuda)?;
        copy_device_async(net.io.hidden_in, hidden, c.dim * 2, st).map_err(cuda)?;
        let sparse = end > c.topk;
        // A graph's grid must cover every later position too.
        let keys = if self.use_graph {
            self.max_seq_len
        } else {
            end
        };
        let pass = || match sampled {
            true => net.draft_sampled(depth, keys, sparse, head),
            false => net.draft(depth, keys, sparse, head),
        };
        let graphs = match sampled {
            true => &mut self.sampled_graphs,
            false => &mut self.graphs,
        };
        if self.use_graph {
            graphs[depth - 1][usize::from(sparse)].run(st, pass)
        } else {
            pass()
        }
        .map_err(cuda)
    }

    /// [`Self::draft_chain_with_head`] for a target that samples with `params`: draws each draft
    /// from the drafter's own 16 best tokens with [`sample_topk_proposal`]. Returns the drafts
    /// and the distribution each was drawn from. `history` must hold `anchor_token` already.
    ///
    /// Without penalties the chain runs in one go and takes one `u64` from `rng`, which seeds the
    /// device's generator. Otherwise it is [`Self::draft_chain_sampled_by_step`].
    #[allow(clippy::too_many_arguments)]
    pub fn draft_chain_sampled_with_head(
        &mut self,
        anchor_token: u32,
        target_hidden_ptr: u64,
        depth: usize,
        head: DraftHeadRef<'_>,
        params: &SamplingParams,
        history: &TokenHistory,
        rng: &mut Rng,
    ) -> Result<(Vec<u32>, Vec<Proposal>), String> {
        if !device_samples(params) {
            return self.draft_chain_sampled_by_step(
                anchor_token,
                target_hidden_ptr,
                depth,
                head,
                params,
                history,
                rng,
            );
        }
        let head = self.begin_chain(anchor_token, depth, head)?;
        if head != self.sampled_graph_head {
            self.sampled_graphs = empty_graphs();
            self.sampled_graph_head = head;
        }
        let sampler = DraftSampler {
            seed: rng.next_u64(),
            temperature: params.temperature,
            top_p: params.top_p,
            min_p: params.min_p,
            top_k: params.top_k,
        };
        self.broken = true;
        let end = self.pos + depth;
        let (at, sampler) = (self.net.io.sampler, sampler.to_bytes());
        copy_to_device_sync(at, &sampler).map_err(cuda)?;
        let enqueued = self.enqueue_draft(anchor_token, target_hidden_ptr, depth, head, true);
        // The copy below waits for the chain; after an error, this does.
        let stream = &self.net.layers.stream;
        if enqueued.is_err() {
            stream.synchronize().map_err(cuda).and(enqueued)?;
        }
        let mut bytes = vec![0u8; MAX_DRAFT_DEPTH * 8 + depth * TOPK16_OUT_BYTES];
        copy_from_device_on_stream(&mut bytes, self.net.io.drafts, stream).map_err(cuda)?;
        self.broken = false;
        self.pos = end;
        Ok(sampled_chain(&bytes, depth))
    }

    /// [`Self::draft_chain_sampled_with_head`] that draws on the host after every step, with
    /// whatever parameters and `rng` itself.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn draft_chain_sampled_by_step(
        &mut self,
        anchor_token: u32,
        target_hidden_ptr: u64,
        depth: usize,
        head: DraftHeadRef<'_>,
        params: &SamplingParams,
        history: &TokenHistory,
        rng: &mut Rng,
    ) -> Result<(Vec<u32>, Vec<Proposal>), String> {
        let head = self.begin_chain(anchor_token, depth, head)?;
        if head != self.step_graph_head {
            self.step_graphs = empty_step_graphs();
            self.step_graph_head = head;
        }
        self.broken = true;
        let end = self.pos + depth;
        let (mut drafts, mut proposals) = (Vec::with_capacity(depth), Vec::with_capacity(depth));
        let mut token = anchor_token;
        for step in 0..depth {
            let hidden = (step == 0).then_some(target_hidden_ptr);
            let enqueued = self.enqueue_sampled_step(token, self.pos + step, hidden, head);
            let (stream, best) = (&self.net.layers.stream, self.net.io.topk16_out);
            stream.synchronize().map_err(cuda).and(enqueued)?;
            let mut bytes = [0u8; TOPK16_OUT_BYTES];
            copy_from_device_on_stream(&mut bytes, best, stream).map_err(cuda)?;
            let candidates = topk16_entries(&bytes);
            let proposal;
            (token, proposal) = sample_topk_proposal(&candidates, params, history, &drafts, rng);
            drafts.push(token);
            proposals.push(proposal);
        }
        self.broken = false;
        self.pos = end;
        Ok((drafts, proposals))
    }

    /// The step at position `pos` of a sampled chain. The first one brings the target's hidden
    /// state. Expects an idle stream, since the inputs are overwritten.
    fn enqueue_sampled_step(
        &mut self,
        token: u32,
        pos: usize,
        hidden: Option<u64>,
        head: DraftHeadKey,
    ) -> Result<(), String> {
        let net = &self.net;
        let (st, c) = (&net.layers.stream, &net.layers.cfg);
        copy_to_device_sync(net.io.tokens, &token.to_le_bytes()).map_err(cuda)?;
        copy_to_device_sync(net.io.pos, &(pos as i32).to_le_bytes()).map_err(cuda)?;
        if let Some(hidden) = hidden {
            copy_device_async(net.io.hidden_in, hidden, c.dim * 2, st).map_err(cuda)?;
        }
        let (first, sparse) = (hidden.is_some(), pos + 1 > c.topk);
        // A graph's grid must cover every later position too.
        let keys = if self.use_graph {
            self.max_seq_len
        } else {
            pos + 1
        };
        let pass = || net.sampled_step(first, keys, sparse, head);
        if self.use_graph {
            self.step_graphs[usize::from(first)][usize::from(sparse)].run(st, pass)
        } else {
            pass()
        }
        .map_err(cuda)
    }

    /// Shows the drafter tokens the target has appended to its sequence, with the target's
    /// hidden state after each at `target_hiddens` (`[tokens, dim]` BF16 on the device).
    ///
    /// Every appended token must be shown once and in order: prompt chunks, single decode steps,
    /// and the committed part of a verify pass. Rows drafted since the last call are dropped.
    pub fn prefill_sync(&mut self, tokens: &[u32], target_hiddens: u64) -> Result<(), String> {
        self.check(tokens)?;
        self.pos = self.synced_pos();
        self.map_rows(self.seen + tokens.len())?;
        for (i, chunk) in tokens.chunks(PREFILL_ROWS).enumerate() {
            let hiddens = bf16_at(target_hiddens, i * PREFILL_ROWS * self.net.layers.cfg.dim);
            self.broken = true;
            let enqueued = self.enqueue_sync(chunk, hiddens);
            let stream = &self.net.layers.stream;
            stream.synchronize().map_err(cuda).and(enqueued)?;
            self.broken = false;
            self.seen += chunk.len();
            self.pos = self.synced_pos();
        }
        Ok(())
    }

    /// [`Self::prefill_sync`] for `tokens` whose hidden states are gone, as after batched steps.
    /// Their rows, and the one that the next token adds, are made from the tokens alone; only the
    /// first still has the hidden state before it, if the drafter kept that. Such rows draft
    /// worse, which costs only time.
    pub(crate) fn sync_without_hiddens(&mut self, tokens: &[u32]) -> Result<(), String> {
        self.check(tokens)?;
        self.ctx.set_current().map_err(cuda)?;
        let rows = tokens.len().min(PREFILL_ROWS);
        let bytes = rows * self.net.layers.cfg.dim * 2;
        let mut zeros = DeviceBuffer::alloc(bytes).map_err(cuda)?;
        zeros.memset_zero(&self.net.layers.stream).map_err(cuda)?;
        let synced = tokens
            .chunks(PREFILL_ROWS)
            .try_for_each(|chunk| self.prefill_sync(chunk, zeros.as_device_ptr()));
        // Nothing may use the buffer any more when it is freed.
        let idle = self.net.layers.stream.synchronize().map_err(cuda);
        synced.and(idle)
    }

    fn enqueue_sync(&self, tokens: &[u32], hiddens: u64) -> Result<(), String> {
        let (net, io, dim) = (&self.net, &self.net.io, self.net.layers.cfg.dim);
        // The first token of a sequence has no hidden state before it, hence no row.
        let paired = if self.seen == 0 { &tokens[1..] } else { tokens };
        let ids: Vec<u8> = paired.iter().flat_map(|t| t.to_le_bytes()).collect();
        copy_to_device_sync(io.tokens, &ids).map_err(cuda)?;
        copy_to_device_sync(io.pos, &(self.pos as i32).to_le_bytes()).map_err(cuda)?;
        let rows = paired.len();
        let enqueue = || -> Launch {
            if rows > 0 {
                let carried = usize::from(self.seen > 0);
                net.fuse((0, carried), io.tokens, io.carry)?;
                let rest = io.tokens + 4 * carried as u64;
                net.fuse((carried, rows - carried), rest, hiddens)?;
                net.write_cache(rows)?;
            }
            let last = bf16_at(hiddens, (tokens.len() - 1) * dim);
            copy_device_async(io.carry, last, dim * 2, &net.layers.stream)
        };
        enqueue().map_err(cuda)
    }

    /// Drops the cache rows from `new_pos` on. Dropping rows of the target's sequence, not just
    /// drafts, also forgets the hidden state that the next pair needs; that row is then made
    /// from its token alone.
    pub fn rewind(&mut self, new_pos: usize) -> Result<(), String> {
        if new_pos > self.pos {
            return Err(format!(
                "cannot rewind the MTP cache from {} to {new_pos} rows",
                self.pos
            ));
        }
        if new_pos < self.synced_pos() {
            self.forget_carry()?;
            self.seen = new_pos + 1;
        }
        self.pos = new_pos;
        Ok(())
    }

    /// Starts a new sequence.
    pub fn reset(&mut self) -> Result<(), String> {
        self.broken = true;
        self.forget_carry()?;
        (self.seen, self.pos) = (0, 0);
        if self.shrink {
            self.planes.release(&self.net.layers.stream)?;
        }
        self.broken = false;
        Ok(())
    }

    /// Continues a sequence of `tokens` whose cache rows were just written by a restore. A
    /// checkpoint does not hold the target's last hidden state, so the next row is made from
    /// its token alone.
    pub(crate) fn resume(&mut self, tokens: usize) -> Result<(), String> {
        self.broken = true;
        self.forget_carry()?;
        self.seen = tokens;
        self.pos = self.synced_pos();
        self.broken = false;
        Ok(())
    }

    fn forget_carry(&mut self) -> Result<(), String> {
        self.ctx.set_current().map_err(cuda)?;
        self.state.zero(&self.net.layers.stream)?;
        self.net.layers.stream.synchronize().map_err(cuda)
    }

    /// Backs the first `rows` cache rows with memory.
    pub(crate) fn map_rows(&mut self, rows: usize) -> Result<(), String> {
        if rows > self.max_seq_len {
            return Err(format!(
                "MTP cache of {rows} rows exceeds max_seq_len {}",
                self.max_seq_len
            ));
        }
        self.ctx.set_current().map_err(cuda)?;
        let l = &self.net.layers;
        self.planes
            .ensure(l.cfg.cache_row_bytes(), rows, &l.stream)?;
        l.stream.synchronize().map_err(cuda)
    }

    /// Makes the cache readable for `tokens` tokens of the target's sequence. The last row still
    /// lacks its token, but a checkpoint may keep it for good as part of a full page, so it
    /// becomes a zero key and value.
    pub(crate) fn prepare_save(&mut self, tokens: usize) -> Result<(), String> {
        self.map_rows(tokens)?;
        let Some(last) = tokens.checked_sub(1) else {
            return Ok(());
        };
        for (plane, bytes) in self
            .net
            .layers
            .cfg
            .cache_row_bytes()
            .into_iter()
            .enumerate()
        {
            self.write_plane(plane, (last, 1), &vec![0; bytes])?;
        }
        Ok(())
    }

    pub(crate) fn mapped_rows(&self) -> usize {
        let row_bytes = self.net.layers.cfg.cache_row_bytes();
        self.planes.mapped_rows(row_bytes, self.max_seq_len)
    }

    /// Reads rows `(start, count)` of the KV plane (0) or the indexer plane (1).
    pub(crate) fn read_plane(
        &self,
        plane: usize,
        rows: (usize, usize),
        dst: &mut [u8],
    ) -> Result<(), String> {
        let at = self.rows_at(plane, rows, dst.len())?;
        self.ctx.set_current().map_err(cuda)?;
        copy_from_device_on_stream(dst, at, &self.net.layers.stream).map_err(cuda)
    }

    pub(crate) fn write_plane(
        &mut self,
        plane: usize,
        rows: (usize, usize),
        src: &[u8],
    ) -> Result<(), String> {
        let at = self.rows_at(plane, rows, src.len())?;
        self.ctx.set_current().map_err(cuda)?;
        copy_to_device_sync(at, src).map_err(cuda)
    }

    fn rows_at(&self, plane: usize, rows: (usize, usize), bytes: usize) -> Result<u64, String> {
        let l = &self.net.layers;
        let row_bytes = l.cfg.cache_row_bytes();
        let base = l.caches[0].get(plane).ok_or("invalid MTP cache plane")?;
        plane_rows_at(*base, row_bytes[plane], rows, bytes, self.mapped_rows())
    }

    fn check(&self, tokens: &[u32]) -> Result<(), String> {
        if self.broken {
            return Err("MTP state is invalid after a failed step; reset first".into());
        }
        if tokens.is_empty() {
            return Err("the MTP drafter needs at least one token".into());
        }
        let vocab = self.net.layers.cfg.vocab;
        match tokens.iter().find(|&&t| t as usize >= vocab) {
            Some(t) => Err(format!("token {t} is outside the vocabulary of {vocab}")),
            None => Ok(()),
        }
    }
}

impl Drop for NemoChonkMtpDrafter {
    fn drop(&mut self) {
        // The fields free device memory, so finish its users first. Nothing to do on failure.
        let _ = self.ctx.set_current();
        let _ = self.net.layers.stream.synchronize();
    }
}

/// The `(token, logit)` pairs of `topk16_mapped`'s output.
fn topk16_entries(bytes: &[u8; TOPK16_OUT_BYTES]) -> Vec<(u32, f32)> {
    let word = |b: &[u8; 4]| u32::from_le_bytes(*b);
    let words = bytes.as_chunks::<4>().0.as_chunks::<2>().0.iter();
    words
        .map(|[id, logit]| (word(id), f32::from_bits(word(logit))))
        .collect()
}

/// Refuses to allocate `bytes` that do not fit the host's memory.
fn check_budget(bytes: u64, what: &str) -> Result<(), String> {
    let host = HostMemInfo::read_proc_meminfo().map_err(|e| e.to_string())?;
    let guard = MemoryGuard::new(MemoryGuardConfig {
        max_mem_bytes: None,
        os_reserve_bytes: None,
    });
    plan_vmm_startup(&guard, &host, bytes, 0, 0)
        .map(|_| ())
        .map_err(|e| format!("{what} memory budget: {e}"))
}

/// The kernel reads the head at these rows unchecked, and ties go to the first.
fn check_shortlist(ids: &[u32], vocab: usize) -> Result<(), String> {
    if ids.is_empty() || !ids.is_sorted_by(|a, b| a < b) {
        return Err("a draft shortlist holds ascending, distinct tokens".into());
    }
    match ids.last() {
        Some(&last) if last as usize >= vocab => Err(format!(
            "shortlist token {last} is outside the vocabulary of {vocab}"
        )),
        _ => Ok(()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model_engine::BareModelEngine;
    use crate::nemochonk_cuda::tests::{argmax, compare, full_params, realdims_dir};
    use crate::nemochonk_cuda::NemoChonkCudaOptions;
    use crate::nemochonk_engine::tests::synth_tokenizer;
    use crate::nemochonk_engine::{verify_sampled, NemoChonkEngine, NemoChonkEngineOptions};
    use crate::nemochonk_ref::{bf16_round, NemoChonkRefEngine, RefOptions};
    use crate::sampling::SamplingScratch;
    use serde_json::json;

    #[test]
    fn nemochonk_pca_head_selection() {
        let choose = |full, q4, pca| select_head(262144, 3072, full, q4, pca);
        let default = Builtin::Pca(Shape::new(262144, 3072, 256, 2048).unwrap());
        assert_eq!(choose(false, None, None), default);
        assert_eq!(choose(false, Some("0"), Some("1")), default);
        assert_eq!(choose(false, None, Some("0")), Builtin::Q4);
        assert_eq!(choose(false, Some("1"), Some("1")), Builtin::Q4);
        assert_eq!(choose(true, Some("1"), None), Builtin::Full);
    }

    #[test]
    fn nemochonk_accepts_drafts_up_to_the_first_mismatch() {
        assert_eq!(accepted_drafts(&[5, 6, 7], &[5, 6, 7, 8]), 3);
        assert_eq!(accepted_drafts(&[5, 9, 7], &[5, 6, 7, 8]), 1);
        assert_eq!(accepted_drafts(&[9, 6, 7], &[5, 6, 7, 8]), 0);
        assert_eq!(accepted_drafts(&[], &[5]), 0);
    }

    /// Whatever is drafted, tokens follow the target's distribution, and a draft is accepted
    /// with the probability the target gives it.
    #[test]
    fn nemochonk_verify_row_samples_the_target_distribution() {
        let p = [0.5f32, 0.0, 0.2, 0.3];
        let n = 200_000;
        for draft in [None, Some(0), Some(1), Some(2), Some(3)] {
            let mut rng = Rng::from_seed(Some(7));
            let mut counts = [0u32; 4];
            for _ in 0..n {
                counts[verify_row(TargetProbs::Dense(&p), draft, &mut rng) as usize] += 1;
            }
            assert_eq!(counts[1], 0, "draft {draft:?}");
            for (count, want) in counts.iter().zip(p) {
                let got = *count as f32 / n as f32;
                // Over five standard deviations.
                assert!(
                    (got - want).abs() < 0.006,
                    "draft {draft:?}: {got} for {want}"
                );
            }
        }
    }

    /// `sample_topk_proposal` for one draw, with what must hold for every proposal checked.
    fn propose(
        candidates: &[(u32, f32)],
        params: &SamplingParams,
        history: &TokenHistory,
        pending: &[u32],
        rng: &mut Rng,
    ) -> (u32, Proposal) {
        let (draft, q) = sample_topk_proposal(candidates, params, history, pending, rng);
        let label = format!("{candidates:?} {params:?}: {draft} from {q:?}");
        let sum: f64 = q.iter().map(|e| f64::from(e.1)).sum();
        assert!((sum - 1.0).abs() < 1e-6, "{label}");
        assert!(q.iter().all(|e| e.1 > 0.0 && e.1 <= 1.0), "{label}");
        assert!(q.is_sorted_by(|a, b| a.1 >= b.1), "{label}");
        assert_eq!(q.iter().filter(|e| e.0 == draft).count(), 1, "{label}");
        let mut ids: Vec<u32> = q.iter().map(|e| e.0).collect();
        ids.sort_unstable();
        assert!(ids.is_sorted_by(|a, b| a < b), "{label}");
        (draft, q)
    }

    fn sampled(temperature: f32) -> SamplingParams {
        SamplingParams {
            temperature,
            ..Default::default()
        }
    }

    /// The proposal is what the target would make of a vocabulary of just the candidates, for
    /// every parameter alone and all together, with ties and penalties.
    #[test]
    fn nemochonk_proposals_apply_the_sampling_parameters() {
        let candidates = [
            (9, 4.0),
            (2, 3.0),
            (5, 3.0),
            (11, 3.0),
            (7, 1.0),
            (0, -2.0),
            (4, -6.0),
        ];
        let mut logits = [f32::NEG_INFINITY; 12];
        candidates.iter().for_each(|&(t, v)| logits[t as usize] = v);
        let hermes = SamplingParams {
            min_p: 0.005,
            ..sampled(1.0)
        };
        let penalized = SamplingParams {
            repetition_penalty: 1.3,
            presence_penalty: 0.7,
            ..hermes.clone()
        };
        let all = [
            (sampled(1.0), 7),
            (sampled(0.3), 7),
            // exp(-10) is below 0.005 of the best, and so is exp(-6).
            (hermes.clone(), 5),
            (
                SamplingParams {
                    top_p: 0.6,
                    ..sampled(1.0)
                },
                2,
            ),
            (
                SamplingParams {
                    top_p: 0.0,
                    ..sampled(1.0)
                },
                1,
            ),
            // The cut goes through the tie of 2, 5 and 11.
            (
                SamplingParams {
                    top_k: 3,
                    ..sampled(1.0)
                },
                3,
            ),
            (
                SamplingParams {
                    top_k: 1,
                    ..hermes.clone()
                },
                1,
            ),
            (
                SamplingParams {
                    temperature: 0.0,
                    ..penalized.clone()
                },
                1,
            ),
            (penalized.clone(), 5),
            (
                SamplingParams {
                    top_k: 4,
                    top_p: 0.9,
                    temperature: 0.8,
                    ..penalized
                },
                4,
            ),
        ];
        let mut rng = Rng::from_seed(Some(1));
        for (params, support) in all {
            let mut history = params.history(&[9, 0]);
            history.push(2);
            for pending in [&[][..], &[9], &[7, 5, 7]] {
                let (_, q) = propose(&candidates, &params, &history, pending, &mut rng);
                let want = params.probs(&logits, logits.len(), &history, pending);
                for (token, want) in (0..).zip(&want) {
                    let got = q.iter().find(|e| e.0 == token).map_or(0.0, |e| e.1);
                    assert!(
                        (got - want).abs() < 1e-6,
                        "{params:?} {pending:?} {token}: {got} for {want}"
                    );
                }
                if pending.is_empty() && !params.has_penalties() {
                    assert_eq!(q.len(), support, "{params:?}: {q:?}");
                }
            }
        }
        // The kept side of a tie is that of the lowest tokens.
        let top3 = SamplingParams {
            top_k: 3,
            ..sampled(1.0)
        };
        let (_, q) = propose(&candidates, &top3, &TokenHistory::default(), &[], &mut rng);
        assert_eq!(q.iter().map(|e| e.0).collect::<Vec<_>>(), [9, 2, 5]);
    }

    /// A penalty moves mass off the earlier drafts of the same chain.
    #[test]
    fn nemochonk_proposals_penalize_pending_drafts() {
        let params = SamplingParams {
            presence_penalty: 50.0,
            ..sampled(1.0)
        };
        let (candidates, history) = ([(3, 5.0), (8, 4.0)], params.history(&[]));
        let mut rng = Rng::from_seed(Some(2));
        let (_, q) = propose(&candidates, &params, &history, &[], &mut rng);
        assert_eq!(q[0].0, 3);
        let (draft, _) = propose(&candidates, &params, &history, &[3], &mut rng);
        assert_eq!(draft, 8);
        // Without penalties they do not matter.
        let (_, free) = propose(&candidates, &sampled(1.0), &history, &[3], &mut rng);
        assert_eq!(free, q);
    }

    #[test]
    fn nemochonk_proposals_are_valid_whatever_the_input() {
        const NONE: f32 = f32::NEG_INFINITY;
        let history = TokenHistory::default();
        let mut rng = Rng::from_seed(Some(3));
        let certain = [
            // Nothing to choose from: the first candidate, or token 0.
            (vec![], 0),
            (vec![(6, NONE), (1, NONE)], 6),
            (vec![(6, f32::NAN), (1, f32::INFINITY)], 6),
            // The padding of a short shortlist never wins.
            (vec![(6, -3.0), (0, NONE), (0, NONE)], 6),
            (vec![(6, -1e38)], 6),
            // The rest underflows.
            (vec![(6, 3e38), (1, -3e38)], 6),
            (vec![(6, 1000.0), (1, 0.0)], 6),
            // A repeated token counts once.
            (vec![(6, 1.0), (6, 1.0)], 6),
        ];
        for (candidates, want) in &certain {
            for temperature in [1.0, 0.0, -1.0] {
                let (draft, q) =
                    propose(candidates, &sampled(temperature), &history, &[], &mut rng);
                assert_eq!((draft, q), (*want, vec![(*want, 1.0)]), "{candidates:?}");
            }
        }
        let odd = [f32::NAN, f32::INFINITY, 1e-30, 1e30];
        let odd = odd.into_iter().flat_map(|x| {
            [
                sampled(x),
                SamplingParams {
                    min_p: x,
                    ..sampled(1.0)
                },
                SamplingParams {
                    top_p: x,
                    ..sampled(1.0)
                },
                SamplingParams {
                    presence_penalty: x,
                    ..sampled(1.0)
                },
                SamplingParams {
                    repetition_penalty: x,
                    ..sampled(1.0)
                },
            ]
        });
        for params in odd.chain([SamplingParams {
            repetition_penalty: 0.0,
            ..sampled(1.0)
        }]) {
            for candidates in [&[(6, 2.0), (1, 2.0), (3, -1.0)][..], &[(6, 0.0)]] {
                propose(
                    candidates,
                    &params,
                    &params.history(&[6]),
                    &[1, 3],
                    &mut rng,
                );
            }
        }
        // Ties at temperature zero go to the lowest token.
        let tied = [(8, 2.0), (3, 2.0)];
        assert_eq!(propose(&tied, &sampled(0.0), &history, &[], &mut rng).0, 3);
    }

    /// Drafts follow their proposal, and what the target makes of them follows the target. The
    /// drafter disagrees with the target, proposes a token the target rules out, and misses
    /// others that it does not.
    #[test]
    fn nemochonk_sampled_proposals_are_lossless() {
        const RUNS: usize = 100_000;
        let target = [2.0f32, 1.0, 0.5, -9.0, 1.5, 0.0, 1.9, -0.5];
        let candidates = [(4, 3.0), (3, 2.0), (0, 1.8), (1, 0.4), (2, -8.0)];
        let penalized = SamplingParams {
            repetition_penalty: 1.2,
            presence_penalty: 0.4,
            min_p: 0.005,
            ..sampled(1.0)
        };
        let mut scratch = SamplingScratch::default();
        for params in [
            SamplingParams {
                min_p: 0.005,
                ..sampled(1.0)
            },
            SamplingParams {
                top_p: 0.8,
                ..sampled(0.7)
            },
            // A sparse target.
            SamplingParams {
                top_k: 3,
                ..sampled(1.0)
            },
            SamplingParams {
                temperature: 0.0,
                ..penalized.clone()
            },
            penalized,
        ] {
            let mut history = params.history(&[0, 5]);
            history.push(4);
            let p = scratch.target_probs(&params, &target, 8, &history, &[]);
            let mut rng = Rng::from_seed(Some(9));
            let (mut drafts, mut tokens, mut accepted) = ([0usize; 8], [0usize; 8], 0);
            let mut proposal = Vec::new();
            for _ in 0..RUNS {
                let draft;
                (draft, proposal) =
                    sample_topk_proposal(&candidates, &params, &history, &[], &mut rng);
                let token = verify_sampled(p, draft, &proposal, &mut rng);
                drafts[draft as usize] += 1;
                tokens[token as usize] += 1;
                accepted += usize::from(token == draft);
            }
            let follows = |counts: &[usize; 8], want: &dyn Fn(u32) -> f32, what: &str| {
                for (token, &count) in (0..).zip(counts) {
                    let (got, want) = (count as f64 / RUNS as f64, f64::from(want(token)));
                    let sigma = (want * (1.0 - want) / RUNS as f64).max(0.0).sqrt();
                    let label = format!("{params:?}, {what} {token}: {got} for {want}");
                    assert!((got - want).abs() <= 5.0 * sigma + 1e-6, "{label}");
                }
            };
            let q = |token: u32| proposal.iter().find(|e| e.0 == token).map_or(0.0, |e| e.1);
            follows(&drafts, &q, "draft");
            follows(&tokens, &|token| p.prob(token), "token");
            // The overlap of the two, which is the most that any scheme can accept.
            let overlap: f64 = (0..8).map(|t| f64::from(q(t).min(p.prob(t)))).sum();
            let rate = accepted as f64 / RUNS as f64;
            assert!(
                (rate - overlap).abs() < 0.01,
                "{params:?}: {rate} for {overlap}"
            );
        }
    }

    #[test]
    fn nemochonk_topk16_entries_are_read_in_order() {
        let mut bytes = [0u8; TOPK16_OUT_BYTES];
        for (i, entry) in bytes.as_chunks_mut::<8>().0.iter_mut().enumerate() {
            entry[..4].copy_from_slice(&(100 + i as u32).to_le_bytes());
            entry[4..].copy_from_slice(&(-(i as f32)).to_le_bytes());
        }
        let entries = topk16_entries(&bytes);
        assert_eq!(entries.len(), 16);
        assert_eq!((entries[0], entries[15]), ((100, 0.0), (115, -15.0)));
    }

    #[test]
    fn nemochonk_sampled_chains_are_read_without_padding() {
        let mut bytes = vec![0u8; MAX_DRAFT_DEPTH * 8 + 2 * TOPK16_OUT_BYTES];
        let mut put = |at: usize, id: u32, p: f32| {
            bytes[at..at + 4].copy_from_slice(&id.to_le_bytes());
            bytes[at + 4..at + 8].copy_from_slice(&p.to_le_bytes());
        };
        put(0, 7, 0.25);
        put(8, 3, 1.0);
        let steps = MAX_DRAFT_DEPTH * 8;
        put(steps, 5, 0.75);
        put(steps + 8, 7, 0.25);
        put(steps + TOPK16_OUT_BYTES, 3, 1.0);
        let (drafts, proposals) = sampled_chain(&bytes, 2);
        assert_eq!(drafts, [7, 3]);
        assert_eq!(proposals, [vec![(5, 0.75), (7, 0.25)], vec![(3, 1.0)]]);
    }

    #[test]
    fn nemochonk_device_samples_unless_the_host_must() {
        let hermes = SamplingParams {
            min_p: 0.005,
            top_p: 0.9,
            top_k: 40,
            ..sampled(1.0)
        };
        assert!(device_samples(&hermes) && device_samples(&sampled(0.0)));
        for set in [
            (|p| p.repetition_penalty = 1.1) as fn(&mut SamplingParams),
            |p| p.presence_penalty = 0.5,
            |p| p.presence_penalty = f32::NAN,
            |p| p.temperature = f32::INFINITY,
            |p| p.top_p = f32::NAN,
            |p| p.min_p = f32::NAN,
            |p| p.min_p = 1.5,
        ] {
            let mut params = hermes.clone();
            set(&mut params);
            assert!(!device_samples(&params), "{params:?}");
        }
    }

    #[test]
    fn nemochonk_shortlists_are_checked() {
        assert!(check_shortlist(&[0, 3, 9], 10).is_ok());
        for bad in [&[][..], &[3, 3], &[4, 3], &[3, 10]] {
            assert!(check_shortlist(bad, 10).is_err(), "{bad:?}");
        }
    }

    #[test]
    fn nemochonk_mtp_config_overrides_the_attention_only() {
        let mut params = full_params();
        assert!(Config::parse_mtp(&params).is_err());
        params["mtp"] = json!({
            "n_layers": 1, "depth": 3, "norm_strategy": "megatron", "is_moe": true,
            "shortcut_moe": true,
            "dsa": { "topk": 512, "n_heads": 4, "head_dim": 128, "norm_eps": 1e-6,
                     "fp8_indexer": true, "fp8_kv_cache": false }
        });
        let (c, depth) = Config::parse_mtp(&params).unwrap();
        assert_eq!((c.dim, c.topk, depth), (3072, 512, 3));
        // BF16 key and value, then the FP8 indexer key with its scale.
        assert_eq!(c.cache_row_bytes(), [1024, 132]);
        for (path, value) in [
            ("/mtp/n_layers", json!(2)),
            ("/mtp/is_moe", json!(false)),
            ("/mtp/dsa/fp8_indexer", json!(false)),
        ] {
            let mut params = params.clone();
            *params.pointer_mut(path).unwrap() = value;
            assert!(Config::parse_mtp(&params).is_err(), "{path}");
        }
    }

    #[test]
    #[ignore = "requires the synthetic checkpoint"]
    fn nemochonk_mtp_tensors_match_the_loader_realdims() {
        let dir = realdims_dir();
        let planned = |paged, fp8| NemoChonkMtpDrafter::planned_bytes(&dir, 1024, paged, fp8);
        let paged = planned(true, false).unwrap();
        assert_eq!(planned(false, false).unwrap() - paged, 1024 * (1024 + 132));
        assert!(planned(true, true).unwrap() < paged);
    }

    // --- GPU ---

    fn bf16_bytes(values: &[f32]) -> Vec<u8> {
        let bits = |v: &f32| ((bf16_round(*v).to_bits() >> 16) as u16).to_le_bytes();
        values.iter().flat_map(bits).collect()
    }

    fn target(use_cuda_graph: bool, use_vmm_kv: bool) -> NemoChonkCudaEngine {
        let opts = NemoChonkCudaOptions {
            max_seq_len: 1024,
            use_cuda_graph,
            use_vmm_kv,
            verify_rows: 4,
            ..Default::default()
        };
        NemoChonkCudaEngine::load(&realdims_dir(), opts).unwrap()
    }

    fn prompt(n: u32, vocab: usize) -> Vec<u32> {
        (0..n).map(|i| (i * 37 + 11) % vocab as u32).collect()
    }

    #[test]
    #[ignore = "requires GB10 GPU"]
    fn nemochonk_mtp_matches_cpu_ref_and_plain_greedy_realdims() {
        for (graph, vmm) in [(false, false), (true, true)] {
            logits_match_the_reference(graph, vmm);
            rollback_continues_like_plain_decoding(graph, vmm);
            generation_equals_plain_greedy(graph, vmm);
        }
    }

    /// Same tokens and hidden states in, same draft logits out, over a dense (4 tokens) and a
    /// sparse (40) history.
    fn logits_match_the_reference(graph: bool, vmm: bool) {
        let dir = realdims_dir();
        let mut reference = NemoChonkRefEngine::load(
            &dir,
            RefOptions {
                load_mtp: true,
                ..Default::default()
            },
        )
        .unwrap();
        let target = target(graph, vmm);
        let mut mtp = NemoChonkMtpDrafter::load(&dir, &target).unwrap();
        for n in [4, 40] {
            let tokens = prompt(n, target.vocab_size());
            reference.reset();
            reference.mtp_reset();
            let mut hiddens = Vec::new();
            let mut anchor = 0;
            for &token in &tokens {
                anchor = argmax(&reference.decode_step(token).unwrap());
                hiddens.push(reference.last_hidden().to_vec());
            }
            for (&token, hidden) in tokens[1..].iter().zip(&hiddens) {
                reference.mtp_draft_step(token, hidden).unwrap();
            }

            let bytes = bf16_bytes(&hiddens.concat());
            let device = DeviceBuffer::alloc(bytes.len()).unwrap();
            copy_to_device_sync(device.as_device_ptr(), &bytes).unwrap();
            let at = |i: usize| bf16_at(device.as_device_ptr(), i * target.dim());
            mtp.reset().unwrap();
            // Cut anywhere: a prompt chunk, then one token, then the rest.
            mtp.prefill_sync(&tokens[..2], at(0)).unwrap();
            mtp.prefill_sync(&tokens[2..3], at(2)).unwrap();
            mtp.prefill_sync(&tokens[3..], at(3)).unwrap();
            assert_eq!(mtp.synced_pos(), tokens.len() - 1);

            let (mut token, mut hidden) = (anchor, hiddens.last().unwrap().clone());
            for depth in 1..=3 {
                let synced = mtp.synced_pos();
                mtp.rewind(synced).unwrap();
                let drafts = mtp
                    .draft_chain_with_head(anchor, at(tokens.len() - 1), depth, DraftHeadRef::Full)
                    .unwrap();
                let (want, next) = reference.mtp_draft_step(token, &hidden).unwrap();
                let label = format!("graph={graph} vmm={vmm} n={n} draft {depth}");
                let got = mtp.logits().unwrap();
                let worst = compare(&label, &got, &want);
                assert!(worst < 0.05, "{label}: max |diff| {worst}");
                assert_eq!(drafts[depth - 1], argmax(&got), "{label}: device argmax");
                // The reference's choice too, unless its best two are closer than the error.
                let (best, chosen) = (argmax(&want), drafts[depth - 1]);
                let gap = want[best as usize] - want[chosen as usize];
                assert!(gap <= 2.0 * worst, "{label}: drafted {chosen}, not {best}");
                (token, hidden) = (drafts[depth - 1], next);
            }

            // A shortlist of the whole vocabulary drafts the same, and any other stays inside.
            let last = at(tokens.len() - 1);
            let all: Vec<u32> = (0..target.vocab_size() as u32).collect();
            let odd: Vec<u32> = all.iter().copied().filter(|t| t % 2 == 1).collect();
            let mut draft = |ids: Option<&[u32]>| {
                let synced = mtp.synced_pos();
                mtp.rewind(synced).unwrap();
                let ids = ids.map(|ids| mtp.upload_shortlist(ids).unwrap());
                let head = ids
                    .as_ref()
                    .map_or(DraftHeadRef::Full, DraftHeadRef::Shortlist);
                mtp.draft_chain_with_head(anchor, last, 3, head).unwrap()
            };
            assert_eq!(draft(Some(&all)), draft(None));
            assert!(draft(Some(&odd)).iter().all(|t| t % 2 == 1));
        }
    }

    /// Accepting 0, 1, 2 or 3 drafts leaves exactly the state of decoding those tokens.
    fn rollback_continues_like_plain_decoding(graph: bool, vmm: bool) {
        let mut plain = target(graph, vmm);
        let mut spec = target(graph, vmm);
        let mut mtp = NemoChonkMtpDrafter::load(&realdims_dir(), &spec).unwrap();
        let tokens = prompt(20, plain.vocab_size());
        for accepted in 0..=3 {
            let label = format!("graph={graph} vmm={vmm} accepted={accepted}");
            for engine in [&mut plain, &mut spec] {
                engine.reset_caches().unwrap();
            }
            let anchor = plain.prefill_chunk(&tokens, true).unwrap().unwrap();
            let mut truth = vec![anchor];
            let mut rows = Vec::new();
            for i in 0..=accepted {
                truth.push(plain.decode_step(truth[i]).unwrap());
                rows.push(plain.logits().to_vec());
            }

            mtp.reset().unwrap();
            assert_eq!(spec.prefill_chunk(&tokens, true).unwrap(), Some(anchor));
            mtp.prefill_sync(&tokens, spec.hiddens_device_ptr())
                .unwrap();
            mtp.draft_chain(anchor, spec.last_hidden_device_ptr(), 3, None)
                .unwrap();
            // Drafts that the target agrees with `accepted` times.
            let mut verified = truth[..=accepted].to_vec();
            while verified.len() < 4 {
                let wrong = truth.get(verified.len()).copied().unwrap_or(0) + 1;
                verified.push(wrong % spec.vocab_size() as u32);
            }
            let logits = spec.forward_verify_batch(&verified).unwrap();
            assert!(logits[..=accepted] == rows[..], "{label}: verify logits");
            let greedy: Vec<u32> = logits.iter().map(|l| argmax(l)).collect();
            assert_eq!(
                accepted_drafts(&verified[1..], &greedy),
                accepted,
                "{label}"
            );
            spec.commit_verified(1 + accepted).unwrap();
            mtp.prefill_sync(&verified[..=accepted], spec.hiddens_device_ptr())
                .unwrap();
            assert_eq!(spec.pos(), plain.pos(), "{label}");
            assert_eq!(mtp.pos(), spec.pos() - 1, "{label}");

            let mut next = greedy[accepted];
            for step in 0..6 {
                let (a, b) = (plain.decode_step(next), spec.decode_step(next));
                assert!(
                    plain.logits() == spec.logits(),
                    "{label}: step {step} logits"
                );
                assert_eq!(a, b, "{label}: step {step}");
                next = a.unwrap();
            }
        }
    }

    /// A fused sampled chain draws what the host draws step by step from the same generator, from
    /// the same distributions. Its seed alone decides it, and the greedy chain stays as it is.
    #[test]
    #[ignore = "requires GB10 GPU"]
    fn nemochonk_mtp_fused_sampled_chain_matches_host_steps_realdims() {
        let all = [
            sampled(1.0),
            sampled(0.3),
            sampled(0.0),
            SamplingParams {
                min_p: 0.005,
                ..sampled(1.0)
            },
            SamplingParams {
                top_k: 1,
                ..sampled(1.0)
            },
            SamplingParams {
                top_k: 5,
                top_p: 0.8,
                min_p: 0.02,
                ..sampled(1.5)
            },
            SamplingParams {
                top_p: 0.0,
                ..sampled(1.0)
            },
        ];
        for graph in [false, true] {
            let mut target = target(graph, true);
            let mut mtp = NemoChonkMtpDrafter::load(&realdims_dir(), &target).unwrap();
            let q4 = mtp.build_full_q4_head().unwrap();
            let (mut chains, mut distinct) = (0, std::collections::HashSet::new());
            // Both sides of the attention top-k of 8, not across it: there the paths choose
            // between the dense and the sparse attention at different steps.
            for (n, depth) in [(3, 3), (40, 1), (40, 3), (40, MAX_DRAFT_DEPTH)] {
                let tokens = prompt(n, target.vocab_size());
                target.reset_caches().unwrap();
                mtp.reset().unwrap();
                let anchor = target.prefill_chunk(&tokens, true).unwrap().unwrap();
                mtp.prefill_sync(&tokens, target.hiddens_device_ptr())
                    .unwrap();
                let (synced, hidden) = (mtp.synced_pos(), target.last_hidden_device_ptr());
                for head in [DraftHeadRef::Full, DraftHeadRef::Q4(&q4)] {
                    let greedy = mtp
                        .draft_chain_with_head(anchor, hidden, depth, head)
                        .unwrap();
                    mtp.rewind(synced).unwrap();
                    for (params, seed) in all
                        .iter()
                        .zip(1..)
                        .flat_map(|(p, i)| (0..8).map(move |seed| (p, 100 * i + seed)))
                    {
                        let label = format!("graph={graph} n={n} depth={depth} {params:?} {seed}");
                        let history = params.history(&tokens);
                        let mut chain = |fused: bool| {
                            let mut rng = Rng::from_seed(Some(seed));
                            let out = if fused {
                                mtp.draft_chain_sampled_with_head(
                                    anchor, hidden, depth, head, params, &history, &mut rng,
                                )
                            } else {
                                // What the device makes of the seed.
                                rng = Rng::from_raw_state(rng.next_u64());
                                mtp.draft_chain_sampled_by_step(
                                    anchor, hidden, depth, head, params, &history, &mut rng,
                                )
                            };
                            assert_eq!(mtp.pos(), synced + depth, "{label}");
                            mtp.rewind(synced).unwrap();
                            out.unwrap()
                        };
                        let (drafts, proposals) = chain(true);
                        assert_eq!(chain(true), (drafts.clone(), proposals.clone()), "{label}");
                        let (want, want_proposals) = chain(false);
                        assert_eq!(drafts, want, "{label}");
                        assert_eq!(proposals.len(), depth, "{label}");
                        for (step, (q, want)) in proposals.iter().zip(&want_proposals).enumerate() {
                            let sum: f64 = q.iter().map(|e| f64::from(e.1)).sum();
                            assert!((sum - 1.0).abs() < 1e-6, "{label}: {q:?}");
                            assert!(q.iter().any(|e| e.0 == drafts[step]), "{label}: {q:?}");
                            assert_eq!(q.len(), want.len(), "{label}: {q:?} for {want:?}");
                            for &(token, p) in q {
                                let want = want.iter().find(|e| e.0 == token).unwrap().1;
                                assert!((p - want).abs() < 1e-6, "{label}: {p} for {want}");
                            }
                        }
                        if params.temperature == 0.0 || params.top_k == 1 {
                            assert_eq!(drafts, greedy, "{label}");
                        }
                        chains += 1;
                        distinct.insert(drafts);
                    }
                }
            }
            assert!(
                distinct.len() > 8,
                "{} of {chains} chains differ",
                distinct.len()
            );
        }
    }

    fn generation_equals_plain_greedy(graph: bool, vmm: bool) {
        let engine = |load_mtp| {
            let opts = NemoChonkEngineOptions {
                cuda: NemoChonkCudaOptions {
                    max_seq_len: 1024,
                    use_cuda_graph: graph,
                    use_vmm_kv: vmm,
                    ..Default::default()
                },
                load_mtp,
                draft_depth: load_mtp.then_some(3),
                ..Default::default()
            };
            let dir = realdims_dir();
            NemoChonkEngine::load_with_tokenizer(&dir, synth_tokenizer(&dir), opts).unwrap()
        };
        let (mut plain, mut mtp) = (engine(false), engine(true));
        for n in [1, 6, 50] {
            let tokens = prompt(n, plain.vocab_size());
            let run = |engine: &mut NemoChonkEngine| {
                engine.reset_caches().unwrap();
                let mut out = vec![engine.prefill(&tokens).unwrap()];
                while out.len() < 16 {
                    out.push(
                        engine
                            .greedy_step(out[out.len() - 1], 16 - out.len())
                            .unwrap(),
                    );
                }
                out
            };
            assert_eq!(run(&mut plain), run(&mut mtp), "{n} prompt tokens");
        }
        assert_eq!(plain.mtp_stats().rounds, 0);
        let stats = mtp.mtp_stats();
        eprintln!("graph={graph} vmm={vmm}: {stats:?}");
        assert!(stats.rounds > 0 && stats.drafted_tokens >= stats.accepted_tokens);
    }
}
#[path = "nemochonk_mtp_lanes.rs"] mod mtp_lanes;
