//! The assistant shares the target's raw embeddings, LM head and tile workspace.
//! Its non-causal proposal KV is overwritten by causal target features on settle.
use super::lanes::Lane;
use super::*;
use crate::codrafter::{
    CalibCandidate, MultiSourceSuffix, SessionCalibrator, SessionSuffixIndex, SuffixCandidate,
    SuffixQueryScratch, SuffixSource,
};

pub(super) const TAPS: [usize; 5] = [1, 13, 25, 37, 49];
const MASK: u32 = 201818;
const DC: usize = WINDOW + PREFILL - 1;
const DH: usize = 8 * 128;
const PROJECTIONS: [(usize, usize, usize); 7] = [
    (0, Q, H),
    (1, DH, H),
    (2, DH, H),
    (4, H, Q),
    (5, I, H),
    (6, I, H),
    (7, H, I),
];

struct DraftLayer {
    proj: Vec<Matrix>,
    norms: [u64; 4],
    conv: [(u64, u64); 2],
    k: u64,
    v: u64,
}
pub(super) struct Draft {
    dk: bare_cuda::dflash2_kernels::Dflash2Kernels,
    ik: bare_cuda::kernels::InklingKernels,
    layers: Vec<DraftLayer>,
    fc: Matrix,
    hidden_norm: u64,
    final_norm: u64,
    selector: u64,
    pred: u64,
    succ: u64,
    pub(super) taps: u64,
    temp: [u64; 10],
    pub(super) steps: usize,
    /// Head columns scored by a proposal: the control tokens and the lowest IDs.
    pub(super) columns: usize,
    _arena: UnifiedArena,
}
impl Draft {
    pub(super) fn kv_rings(&self) -> impl Iterator<Item = (u64, u64)> + '_ {
        self.layers.iter().map(|l| (l.k, l.v))
    }
    /// Exchange the KV rings with those of another lane.
    pub(super) fn swap_rings(&mut self, rings: &mut [[u64; 2]]) {
        for (l, [k, v]) in self.layers.iter_mut().zip(rings) {
            std::mem::swap(&mut l.k, k);
            std::mem::swap(&mut l.v, v);
        }
    }
    /// Layers, and bytes of one K or V ring.
    pub(super) const RINGS: (usize, usize) = (5, DC * DH * 2);
    pub(super) const fn ring_rows() -> usize {
        DC
    }
    pub(super) const fn row_bytes() -> usize {
        DH * 2
    }
    pub(super) fn arena_bytes() -> usize {
        let projections: usize = PROJECTIONS
            .iter()
            .map(|&(_, n, k)| matrix_bytes(n, k))
            .sum();
        let conv = aligned(2 * 2 * H * 2) + aligned(H / 4 * H * 2);
        let layer = projections
            + 2 * conv
            + 2 * aligned(2 * H)
            + 2 * aligned(2 * 128)
            + 2 * aligned(DC * DH * 2);
        let selector = aligned(256 * H * 2) + 2 * aligned(V * 256 * 2);
        let scratch = aligned(TAPS.len() * H * PREFILL * 2) + 10 * aligned(2 * PREFILL * H);
        5 * layer + matrix_bytes(H, TAPS.len() * H) + 2 * aligned(2 * H) + selector + scratch
    }

    pub(super) fn load(dir: &Path, steps: usize, guard: &MemoryGuard) -> Result<Self, String> {
        let cfg = read_json(&dir.join("config.json"))?;
        let d = &cfg["dflash_config"];
        let quant = &cfg["quantization_config"];
        if steps >= DRAFT_B
            || cfg["architectures"] != serde_json::json!(["DFlash2DraftModel"])
            || cfg["hidden_size"] != H
            || cfg["intermediate_size"] != I
            || cfg["vocab_size"] != V
            || cfg["num_hidden_layers"] != 5
            || cfg["num_target_layers"] != L
            || cfg["num_attention_heads"] != 32
            || cfg["num_key_value_heads"] != 8
            || cfg["head_dim"] != 128
            || cfg["is_causal"] != false
            || cfg["sliding_window"] != WINDOW
            || cfg["rope_parameters"]["rope_theta"].as_f64() != Some(500000.)
            || cfg["rms_norm_eps"].as_f64() != Some(1e-5)
            || d["block_size"] != DRAFT_B
            || d["mask_token_id"] != MASK
            || d["target_layer_ids"] != serde_json::json!(TAPS)
            || d["conv_kernel_size"] != 2
            || d["conv_group_size"] != 16
            || d["selector_rank"] != 256
            || d["selector_top_k"] != 16
            || quant["quant_algo"] != "W4A16_NVFP4"
            || quant["group_size"] != 16
        {
            return Err(
                "expected Muse Glimmer 1.5 NVFP4 DFlash-2 assistant and auto or 1..=15 draft steps"
                    .into(),
            );
        }
        let st = ShardedSafetensors::open_dir(dir)?;
        let mut u = Upload {
            st: &st,
            arena: UnifiedArena::allocate_device(Self::arena_bytes(), guard)
                .map_err(|e| e.to_string())?,
            tasks: vec![],
        };
        let mut layers = Vec::new();
        for i in 0..5 {
            let names = PROJECTIONS
                .iter()
                .map(|&(p, n, k)| bind_nvfp4(&st, &format!("layers.{i}.{}", PROJS[p]), n, k))
                .collect::<Result<Vec<_>, _>>()?;
            let mut proj = u.siblings(&names[..3], 1.)?;
            for group in [&names[3..4], &names[4..6], &names[6..]] {
                proj.extend(u.siblings(group, 1.)?);
            }
            let mut t =
                |suffix: &str, shape: &[usize]| u.bf16(&format!("layers.{i}.{suffix}"), shape);
            let norms = [
                t("input_layernorm.weight", &[H])?,
                t("post_attention_layernorm.weight", &[H])?,
                t("self_attn.q_norm.weight", &[128])?,
                t("self_attn.k_norm.weight", &[128])?,
            ];
            let conv = [
                (
                    t("attention_conv.base_kernel", &[2, 2, H])?,
                    t("attention_conv.kernel_projection.weight", &[H / 4, H])?,
                ),
                (
                    t("mlp_conv.base_kernel", &[2, 2, H])?,
                    t("mlp_conv.kernel_projection.weight", &[H / 4, H])?,
                ),
            ];
            layers.push(DraftLayer {
                proj,
                norms,
                conv,
                k: u.alloc(DC * DH * 2)?,
                v: u.alloc(DC * DH * 2)?,
            });
        }
        let fc = u.matrix(&bind_nvfp4(&st, "fc", H, TAPS.len() * H)?, 1.)?;
        let hidden_norm = u.bf16("hidden_norm.weight", &[H])?;
        let final_norm = u.bf16("norm.weight", &[H])?;
        let selector = u.bf16("candidate_selector.hidden_projection.weight", &[256, H])?;
        let pred = u.bf16("candidate_selector.predecessor_codebook", &[V, 256])?;
        let succ = u.bf16("candidate_selector.successor_codebook", &[V, 256])?;
        let taps = u.alloc(TAPS.len() * H * PREFILL * 2)?;
        let mut temp = [0; 10];
        for p in &mut temp {
            *p = u.alloc(2 * PREFILL * H)?;
        }
        run_copy_tasks(&st, &u.tasks)?;
        Ok(Self {
            dk: bare_cuda::dflash2_kernels::Dflash2Kernels::load().map_err(|e| e.to_string())?,
            ik: bare_cuda::kernels::InklingKernels::load().map_err(|e| e.to_string())?,
            layers,
            fc,
            hidden_norm,
            final_norm,
            selector,
            pred,
            succ,
            taps,
            temp,
            steps,
            columns: V,
            _arena: u.arena,
        })
    }

    /// Reorder the assistant's NVFP4 matrices into 64-row groups, in place, with the
    /// target's scratch. Every sibling group starts at a multiple of `GROUP` rows, so
    /// each matrix keeps its own base pointer and the fused readers stay group-aligned.
    pub(super) fn stripe(
        &mut self,
        mg: &MuseGlimmerKernels,
        stream: &CudaStream,
        tmp: u64,
        scratch_bytes: usize,
    ) -> Result<(), String> {
        let stripe = |group: &mut [Matrix]| -> Result<(), String> {
            let (first, n) = (&group[0], group.iter().map(|m| m.n as u32).sum());
            let weights = [first.w, first.sc];
            let rows = mg
                .stripe_projection(stream, weights, first.k as u32, n, tmp, scratch_bytes)
                .map_err(|e| e.to_string())?;
            group.iter_mut().for_each(|m| m.group = rows);
            Ok(())
        };
        stripe(std::slice::from_mut(&mut self.fc))?;
        for l in &mut self.layers {
            // Q, K and V, then O, then gate and up, then down.
            stripe(&mut l.proj[..3])?;
            stripe(&mut l.proj[3..4])?;
            stripe(&mut l.proj[4..6])?;
            stripe(&mut l.proj[6..7])?;
        }
        Ok(())
    }

    /// Cache K and V at `pos`, or at the base of the settled tile.
    fn store(
        &self,
        e: &MuseGlimmerEngine,
        l: &DraftLayer,
        k: u64,
        v: u64,
        (base, pos): (u64, usize),
        n: u32,
    ) -> Result<(), CudaError> {
        let (norm, cap) = (l.norms[3], DC as i32);
        e.mg.draft_heads(&e.stream, k, norm, v, l.k, l.v, cap, base, pos as i32, 8, n)
    }
    /// Append target features for `count` tapped rows. Wide EXACT projections also read the
    /// leftovers up to a whole block, whose results are dropped.
    pub(super) fn context(
        &self,
        e: &MuseGlimmerEngine,
        pos: Option<usize>,
        count: usize,
    ) -> Result<(), CudaError> {
        let s = &e.stream;
        let [x, k, v, ..] = self.temp;
        let n = count as u32;
        let blocks = prefill::is_wide(n) && e.exec_mode() == ExecMode::Exact;
        let all = if blocks { n.next_multiple_of(32) } else { n };
        let at = pos.map_or((e.step + Step::BASE, 0), |pos| (0, pos));
        e.linear(&self.fc, self.taps, x, all)?;
        self.dk
            .reference_rms(s, n, x, self.hidden_norm, H as i32, 1e-5, x)?;
        for l in &self.layers {
            if blocks {
                // Pack the tapped rows once for both K and V rather than
                // rereading both weight matrices every 16 rows.
                e.wide_linears(x, &[(&l.proj[1], k), (&l.proj[2], v)], all)?;
            } else {
                e.fuse(segments(&l.proj[1..3], &[k, v]), H as i32, x, n)?;
            }
            self.store(e, l, k, v, at, n)?;
        }
        Ok(())
    }
    /// Replace the anchor-only device tile with a proposal of up to `rows` rows. The assistant
    /// always scores one block of `DRAFT_B` rows; wider trees keep more of its candidates.
    pub(super) fn propose(&self, e: &MuseGlimmerEngine, rows: usize) -> Result<(), CudaError> {
        let s = &e.stream;
        let (n, m, h) = (DRAFT_B as u32, DRAFT_B as i32, H as i32);
        let [x, norm, tmp, q, _, _, _, attn, ff, up_out, _, head] = e.scratch;
        let [k, v, conv, delta, hproj, topval, topid, sv, si, _] = self.temp;
        let tile = (e.step, 0);
        e.mg.draft_embed(
            s,
            e.step,
            MASK as i32,
            e.embed.w,
            e.embed.sc,
            e.embed.g,
            x,
            n,
        )?;
        for l in &self.layers {
            for a in 0..2 {
                let (base, proj) = l.conv[a];
                self.dk.reference_rms(s, n, x, l.norms[a], h, 1e-5, norm)?;
                self.ik.draft_linear(s, norm, proj, m, h, h / 4, delta)?;
                self.dk
                    .dyn_conv(s, conv, norm, base, delta, m, h, h / 16, 16, 0)?;
                if a == 0 {
                    e.fuse(segments(&l.proj[..3], &[q, k, v]), h, conv, n)?;
                    let (norm, cap) = (l.norms[2], DC as i32);
                    e.mg.draft_heads(s, q, norm, 0, 0, 0, cap, e.step, 0, 32, n)?;
                    self.store(e, l, k, v, tile, n)?;
                    e.mg.draft_att(s, q, l.k, l.v, attn, e.step, cap, WINDOW as i32, n)?;
                    e.linear(&l.proj[3], attn, tmp, n)?;
                } else {
                    let (gate, up) = (&l.proj[4], &l.proj[5]);
                    if e.prefill.mode == ExecMode::Fast {
                        e.fuse(segments(&l.proj[4..6], &[ff, up_out]), h, conv, n)?;
                        e.mg.swiglu(s, ff, up_out, n)?;
                    } else {
                        let w = [gate.w, up.w];
                        let sc = [gate.sc, up.sc];
                        assert_eq!(gate.group, up.group);
                        e.mg.draft_mlp(
                            s, conv, w, sc, [gate.g, up.g], h, I as i32, ff, gate.group,
                        )?;
                    }
                    e.linear(&l.proj[6], ff, tmp, n)?;
                }
                self.dk
                    .dyn_conv(s, conv, tmp, base, delta, m, h, h / 16, 16, 1)?;
                self.ik.residual_add2(s, x, conv, h * m, x)?;
            }
        }
        self.dk
            .reference_rms(s, n, x, self.final_norm, h, 1e-5, norm)?;
        let src = norm + (2 * H) as u64;
        let columns = self.columns as i32;
        let split = columns - (V - CONTROL) as i32;
        let gap = V as i32 - columns;
        let mut columns_of_head = segments(std::slice::from_ref(&e.head), &[head]);
        columns_of_head.end[0] = columns;
        (columns_of_head.split, columns_of_head.gap) = (split, gap);
        e.fuse(columns_of_head, h, src, n - 1)?;
        self.ik
            .draft_linear(s, src, self.selector, m - 1, h, 256, hproj)?;
        self.dk.topk16_bf16(s, topval, topid, sv, si, head, m - 1, columns)?;
        e.mg.draft_tree(
            s,
            e.step,
            topid,
            topval,
            hproj,
            self.pred,
            self.succ,
            V as i32,
            split,
            gap,
            self.steps as i32,
            rows as i32,
            e.prefill.mode == ExecMode::Exact,
        )
    }

    /// `context` after the settled tiles of several lanes, `rows` rows each. `taps` receives
    /// the features of all of them, so that each matrix is read once.
    pub(super) fn context_lanes(
        &self,
        e: &MuseGlimmerEngine,
        lanes: &[&Lane],
        taps: u64,
        rows: usize,
    ) -> Result<(), CudaError> {
        let s = &e.stream;
        let [x, k, v, ..] = self.temp;
        let n = (lanes.len() * rows) as u32;
        let fast = |m, k, x| e.fuse_as(ExecMode::Fast, m, k, x, n);
        let bytes = rows * TAPS.len() * H * 2;
        for (i, lane) in lanes.iter().enumerate() {
            bare_cuda::copy_device_async(taps + (i * bytes) as u64, lane.taps, bytes, s)?;
        }
        fast(segments(std::slice::from_ref(&self.fc), &[x]), self.fc.k, taps)?;
        self.dk
            .reference_rms(s, n, x, self.hidden_norm, H as i32, 1e-5, x)?;
        for (index, l) in self.layers.iter().enumerate() {
            fast(segments(&l.proj[1..3], &[k, v]), H as i32, x)?;
            for (i, lane) in lanes.iter().enumerate() {
                let (k, v) = (row(k, DH, i * rows), row(v, DH, i * rows));
                let [keys, values] = lane.draft_kv[index];
                let (norm, cap) = (l.norms[3], DC as i32);
                let base = lane.step + Step::BASE;
                e.mg.draft_heads(s, k, norm, v, keys, values, cap, base, 0, 8, rows as u32)?;
            }
        }
        Ok(())
    }

    /// `propose` for several lanes, which reads each matrix once. Up to `VERIFY_B / DRAFT_B`
    /// lanes. Always uses the FAST projections: proposals never change the output.
    pub(super) fn propose_lanes(
        &self,
        e: &MuseGlimmerEngine,
        lanes: &[&Lane],
        rows: usize,
    ) -> Result<(), CudaError> {
        assert!(lanes.len() * DRAFT_B <= VERIFY_B);
        let s = &e.stream;
        let (b, m, h) = (DRAFT_B as u32, DRAFT_B as i32, H as i32);
        let n = b * lanes.len() as u32;
        let [x, norm, tmp, q, _, _, _, attn, ff, up_out, _, head] = e.scratch;
        let [k, v, conv, delta, hproj, topval, topid, sv, si, _] = self.temp;
        let fast = |m, k, x| e.fuse_as(ExecMode::Fast, m, k, x, n);
        let at = |p: u64, width: usize, lane: usize| row(p, width, lane * DRAFT_B);
        let (w, sc, g) = (e.embed.w, e.embed.sc, e.embed.g);
        for (i, lane) in lanes.iter().enumerate() {
            e.mg.draft_embed(s, lane.step, MASK as i32, w, sc, g, at(x, H, i), b)?;
        }
        for (index, l) in self.layers.iter().enumerate() {
            for a in 0..2 {
                let (base, proj) = l.conv[a];
                self.dk.reference_rms(s, n, x, l.norms[a], h, 1e-5, norm)?;
                self.ik
                    .linear_bf16_batched(s, norm, proj, n as i32, h, h / 4, delta)?;
                // Convolutions mix the rows of one block.
                let mix = |input: u64, stage: i32| {
                    (0..lanes.len()).try_for_each(|i| {
                        let (out, x) = (at(conv, H, i), at(input, H, i));
                        let delta = at(delta, H / 4, i);
                        self.dk
                            .dyn_conv(s, out, x, base, delta, m, h, h / 16, 16, stage)
                    })
                };
                mix(norm, 0)?;
                if a == 0 {
                    fast(segments(&l.proj[..3], &[q, k, v]), h, conv)?;
                    for (i, lane) in lanes.iter().enumerate() {
                        let [q, k, v] = [(q, Q), (k, DH), (v, DH)].map(|(p, w)| at(p, w, i));
                        let [keys, values] = lane.draft_kv[index];
                        let (cap, step) = (DC as i32, lane.step);
                        e.mg.draft_heads(s, q, l.norms[2], 0, 0, 0, cap, step, 0, 32, b)?;
                        e.mg.draft_heads(s, k, l.norms[3], v, keys, values, cap, step, 0, 8, b)?;
                        let (out, window) = (at(attn, Q, i), WINDOW as i32);
                        e.mg.draft_att(s, q, keys, values, out, step, cap, window, b)?;
                    }
                    fast(segments(&l.proj[3..4], &[tmp]), Q as i32, attn)?;
                } else {
                    fast(segments(&l.proj[4..6], &[ff, up_out]), h, conv)?;
                    e.mg.swiglu(s, ff, up_out, n)?;
                    fast(segments(&l.proj[6..7], &[tmp]), I as i32, ff)?;
                }
                mix(tmp, 1)?;
                self.ik.residual_add2(s, x, conv, h * n as i32, x)?;
            }
        }
        self.dk
            .reference_rms(s, n, x, self.final_norm, h, 1e-5, norm)?;
        let columns = self.columns;
        let split = columns as i32 - (V - CONTROL) as i32;
        let gap = (V - columns) as i32;
        let mut columns_of_head = segments(std::slice::from_ref(&e.head), &[head]);
        columns_of_head.end[0] = columns as i32;
        (columns_of_head.split, columns_of_head.gap) = (split, gap);
        fast(columns_of_head, h, norm)?;
        self.ik
            .linear_bf16_batched(s, norm, self.selector, n as i32, h, 256, hproj)?;
        for (i, lane) in lanes.iter().enumerate() {
            // Skip the anchor's row.
            let first = i * DRAFT_B + 1;
            self.dk.topk16_bf16(
                s, topval, topid, sv, si, row(head, columns, first), m - 1, columns as i32,
            )?;
            // A chain has to fit in the lane's share of the tile.
            let chain = self.steps.min(rows - 1) as i32;
            e.mg.draft_tree(
                s,
                lane.step,
                topid,
                topval,
                row(hproj, 256, first),
                self.pred,
                self.succ,
                V as i32,
                split,
                gap,
                chain,
                rows as i32,
                false,
            )?;
        }
        Ok(())
    }
}

/// Address of BF16 row `i` of `width` values.
fn row(p: u64, width: usize, i: usize) -> u64 {
    p + (i * width * 2) as u64
}

/// A success rate that starts at a prior and follows recent rounds.
#[derive(Clone, Copy)]
struct Rate {
    hits: f32,
    tries: f32,
}
impl Rate {
    fn prior(p: f32) -> Self {
        Self {
            hits: 4. * p,
            tries: 4.,
        }
    }
    fn observe(&mut self, hits: usize, tries: usize) {
        const DECAY: f32 = 0.95;
        if tries > 0 {
            self.hits = self.hits * DECAY + hits as f32;
            self.tries = self.tries * DECAY + tries as f32;
        }
    }
    fn get(self) -> f32 {
        self.hits / self.tries
    }
}

/// A continuation of the current context found by the suffix indexes.
struct Quote {
    tokens: Vec<u32>,
    /// Index into `Codrafter::trust`.
    class: usize,
    matched: usize,
}

/// CPU proposals from the conversation, the turns it dropped and the workspace. They only
/// change which rows a tile verifies, never its output.
pub(super) struct Codrafter {
    suffix: MultiSourceSuffix,
    calib: Option<SessionCalibrator>,
    scratch: SuffixQueryScratch,
    found: Vec<SuffixCandidate>,
    quotes: Vec<Quote>,
    /// How often the first and each later token of a quote is right, by source and match length.
    trust: [[Rate; 2]; 2 * MATCHES.len()],
    /// How often each rank of calibrator candidate is right where the assistant was not.
    calib_trust: [Rate; 3],
    /// Tokens up to the end of the last prompt.
    prompt_end: usize,
}

/// Shortest match of each class, with prior rates.
const MATCHES: [(usize, [f32; 2]); 6] = [
    (2, [0.2, 0.7]),
    (3, [0.3, 0.75]),
    (4, [0.45, 0.8]),
    (6, [0.6, 0.85]),
    (10, [0.8, 0.93]),
    (16, [0.9, 0.96]),
];
const LONGEST: usize = MATCHES[MATCHES.len() - 1].0;
const QUOTES: usize = 4;
/// The indexes stop at this many branches, newest first. Too few would miss the longest match.
const BRANCHES: usize = 64;
/// Matches from here on may replace the assistant's draft, if they should yield `MIN_COPY`
/// tokens. A round with the assistant accepts about five.
const COPY_MATCH: usize = 10;
const MIN_COPY: f32 = 6.;
const CALIB_PER_ROW: usize = 2;
/// Dropped turns to keep, in tokens.
const DROPPED: usize = 1 << 16;
/// Tokens of the generation header that a client may render differently.
const TURN_MARGIN: usize = 8;

impl Codrafter {
    pub(super) fn new(
        resident: &[u32],
        workspace: Option<Arc<WorkspaceSuffixIndex>>,
        calib: bool,
    ) -> Self {
        let mut suffix = MultiSourceSuffix::new();
        suffix.set_workspace(workspace);
        suffix.push_session_tokens(resident);
        Self {
            suffix,
            calib: calib.then(SessionCalibrator::new),
            scratch: SuffixQueryScratch::new(),
            found: Vec::new(),
            quotes: Vec::new(),
            trust: std::array::from_fn(|i| MATCHES[i % MATCHES.len()].1.map(Rate::prior)),
            calib_trust: [0.3, 0.2, 0.05].map(Rate::prior),
            prompt_end: resident.len(),
        }
    }

    pub(super) fn set_workspace(&mut self, workspace: Option<Arc<WorkspaceSuffixIndex>>) {
        self.suffix.set_workspace(workspace);
    }

    pub(super) fn push(&mut self, token: u32) {
        self.suffix.push_session_tokens(&[token]);
    }

    pub(super) fn push_prompt(&mut self, tokens: &[u32]) {
        self.suffix.push_session_tokens(tokens);
        self.prompt_end = self.suffix.session().len();
        if let Some(calib) = &mut self.calib {
            // Only the context of the reply's first tokens.
            calib.observe_round(&tokens[tokens.len().saturating_sub(2)..], None);
        }
    }

    /// The context becomes `new`. Cutting off at most the last reply continues the
    /// conversation: keep what it taught and the text it dropped. Otherwise start over.
    pub(super) fn rebase(&mut self, old: &[u32], new: &[u32]) {
        let continues =
            !new.is_empty() && old.starts_with(new) && new.len() + TURN_MARGIN >= self.prompt_end;
        if !continues {
            let workspace = self.suffix.workspace().cloned();
            *self = Self::new(new, workspace, self.calib.is_some());
            return;
        }
        self.quotes.clear();
        let dropped = &old[new.len()..];
        if self.suffix.online().len() + dropped.len() > DROPPED {
            *self.suffix.online_mut() = SessionSuffixIndex::new();
        }
        self.suffix.push_online_tokens(dropped);
        *self.suffix.session_mut() = SessionSuffixIndex::new();
        self.suffix.push_session_tokens(new);
        self.prompt_end = self.prompt_end.min(new.len());
    }

    /// Look up continuations of `context`. Returns the best one, up to `limit` tokens, if it
    /// should beat the assistant's draft.
    pub(super) fn propose(&mut self, context: &[u32], limit: usize) -> Option<Vec<u32>> {
        self.quotes.clear();
        if limit == 0 {
            return None;
        }
        let mut tail = context[context.len().saturating_sub(LONGEST)..].to_vec();
        let start = tail.len();
        let mut found = std::mem::take(&mut self.found);
        self.query(&tail, limit, &mut found);
        for first in found.iter().take(QUOTES) {
            let matched = usize::from(first.matched_len);
            let class = MATCHES.iter().rposition(|m| matched >= m.0).unwrap_or(0);
            let workspace = first.source == SuffixSource::Workspace;
            tail.truncate(start);
            tail.extend(text(first.tokens()));
            self.quotes.push(Quote {
                tokens: tail[start..].to_vec(),
                class: class + usize::from(workspace) * MATCHES.len(),
                matched,
            });
        }
        // A candidate holds few tokens. Follow the long matches from their own end.
        for i in 0..self.quotes.len() {
            if self.quotes[i].matched < COPY_MATCH {
                continue;
            }
            tail.truncate(start);
            tail.extend(&self.quotes[i].tokens);
            while tail.len() - start < limit {
                let left = limit - (tail.len() - start);
                self.query(&tail, left, &mut found);
                let full = |c: &&SuffixCandidate| usize::from(c.matched_len) == LONGEST;
                let Some(next) = found.first().filter(full) else {
                    break;
                };
                let before = tail.len();
                tail.extend(text(next.tokens()));
                if tail.len() == before {
                    break;
                }
            }
            self.quotes[i].tokens = tail[start..].to_vec();
        }
        self.found = found;
        self.quotes.retain(|q| !q.tokens.is_empty());
        let gain = |q: &Quote| {
            let [first, next] = self.trust[q.class].map(Rate::get);
            // Expected accepted tokens.
            let mut p = first;
            let mut sum = 0.;
            for _ in &q.tokens {
                sum += p;
                p *= next;
            }
            sum
        };
        let best = self
            .quotes
            .iter()
            .filter(|q| q.matched >= COPY_MATCH)
            .max_by(|a, b| gain(a).total_cmp(&gain(b)))?;
        (gain(best) >= MIN_COPY).then(|| best.tokens.clone())
    }

    /// Continuations of `tail`, longest match first.
    fn query(&mut self, tail: &[u32], depth: usize, out: &mut Vec<SuffixCandidate>) {
        self.suffix
            .query_into(tail, BRANCHES, depth, &mut self.scratch, out);
    }

    /// Whether it also learns token successors.
    pub(super) fn calibrates(&self) -> bool {
        self.calib.is_some()
    }

    /// Whether `graft` may change a tree.
    pub(super) fn grafts(&self) -> bool {
        self.calib.is_some() || !self.quotes.is_empty()
    }

    /// Exchange the least probable rows of the assistant's tree for better CPU proposals.
    /// Returns the new tile and a mask of its added rows.
    pub(super) fn graft(&self, tile: &Step, budget: usize, context: &[u32]) -> Option<(Step, u64)> {
        let mut tree = Graft::new(tile);
        for q in &self.quotes {
            let [first, next] = self.trust[q.class].map(Rate::get);
            tree.insert_path(&q.tokens, first, next);
        }
        if let Some(calib) = &self.calib {
            let mut found = Vec::new();
            for row in 0..tile.rows as usize {
                let last = context.len().checked_sub(2).map_or(0, |i| context[i]);
                for (token, rank) in calib_candidates(calib, tile, row, last, !0, &mut found) {
                    let p = tree.nodes[row].prob * self.calib_trust[rank].get();
                    tree.insert(row, token as i32, p);
                }
            }
        }
        tree.finish(tile, budget)
    }

    /// Learn from the tokens that followed `tile` in `resident`.
    pub(super) fn observe(&mut self, tile: &Tile, resident: &[u32]) {
        let next = &resident[(tile.step.pos as usize + 1).min(resident.len())..];
        for q in self.quotes.drain(..) {
            let hits = q.tokens.iter().zip(next).take_while(|(a, b)| a == b).count();
            let tries = q.tokens.len().min(next.len()).min(hits + 1);
            let [first, later] = &mut self.trust[q.class];
            first.observe(hits.min(1), tries.min(1));
            if hits > 0 {
                later.observe(hits - 1, tries - 1);
            }
        }
        let Some(calib) = &mut self.calib else {
            return;
        };
        let last = (tile.step.pos as usize).checked_sub(1).map_or(0, |i| resident[i]);
        let mut found = Vec::new();
        for (&row, &token) in tile.path.iter().zip(next) {
            let own = !tile.grafts;
            for (id, rank) in calib_candidates(calib, &tile.step, row, last, own, &mut found) {
                self.calib_trust[rank].observe(usize::from(id == token), 1);
            }
        }
        let end = tile.path[tile.path.len() - 1];
        let rejected = next.get(tile.path.len() - 1).and_then(|&token| {
            let drafted = first_child(&tile.step, end)?;
            Some((tile.step.ids[end] as u32, drafted, token))
        });
        calib.observe_round(next, rejected);
    }
}

/// Image rows have no token to propose.
fn text(tokens: &[u32]) -> impl Iterator<Item = u32> + '_ {
    tokens.iter().copied().take_while(|&id| (id as usize) < V)
}

/// The most probable proposal after `row`.
fn first_child(step: &Step, row: usize) -> Option<u32> {
    let rows = 1..step.rows as usize;
    rows.into_iter()
        .find(|&r| step.parent[r] == row as i32)
        .map(|r| step.ids[r] as u32)
}

/// Calibrator successors of `row` that no row of `mask` already proposes, with their ranks.
/// `last` is the token before the anchor.
fn calib_candidates(
    calib: &SessionCalibrator,
    step: &Step,
    row: usize,
    last: u32,
    mask: u64,
    found: &mut Vec<CalibCandidate>,
) -> Vec<(u32, usize)> {
    let before = match step.parent[row] {
        parent if parent >= 0 => step.ids[parent as usize] as u32,
        _ => last,
    };
    let drafted = first_child(step, row).unwrap_or(u32::MAX);
    calib.lookup_node(before, step.ids[row] as u32, drafted, found);
    let mut out: Vec<(u32, usize)> = Vec::new();
    for c in found.iter().filter(|c| (c.token as usize) < V) {
        let proposed = (1..step.rows as usize).any(|r| {
            mask >> r & 1 == 1 && step.parent[r] == row as i32 && step.ids[r] as u32 == c.token
        });
        if !proposed && out.iter().all(|&(id, _)| id != c.token) {
            out.push((c.token, usize::from(c.rank)));
        }
    }
    out.truncate(CALIB_PER_ROW);
    out
}

struct Node {
    parent: usize,
    id: i32,
    prob: f32,
}
/// A proposal tree under construction. Parents precede their children and are at least as
/// probable, so the most probable nodes always form a tree.
struct Graft {
    nodes: Vec<Node>,
    drafted: usize,
}
impl Graft {
    fn new(tile: &Step) -> Self {
        let nodes: Vec<_> = (0..tile.rows as usize)
            .map(|r| Node {
                parent: tile.parent[r].max(0) as usize,
                id: tile.ids[r],
                prob: tile.prob[r],
            })
            .collect();
        Self {
            drafted: nodes.len(),
            nodes,
        }
    }

    /// The child of `parent` that holds `id`, added if missing. Sources that agree keep the
    /// higher probability.
    fn insert(&mut self, parent: usize, id: i32, prob: f32) -> usize {
        let same = |(r, n): (usize, &Node)| r > 0 && n.parent == parent && n.id == id;
        let row = self.nodes.iter().enumerate().position(same);
        let row = row.unwrap_or_else(|| {
            self.nodes.push(Node { parent, id, prob });
            self.nodes.len() - 1
        });
        self.nodes[row].prob = self.nodes[row].prob.max(prob);
        row
    }

    fn insert_path(&mut self, tokens: &[u32], first: f32, next: f32) {
        let mut row = 0;
        for (i, &token) in tokens.iter().enumerate() {
            let p = self.nodes[row].prob * if i == 0 { first } else { next };
            row = self.insert(row, token as i32, p);
        }
    }

    /// Keep the `budget` most probable nodes. `None` if none of them is new.
    fn finish(self, tile: &Step, budget: usize) -> Option<(Step, u64)> {
        let nodes = &self.nodes;
        let mut order: Vec<usize> = (0..nodes.len()).collect();
        // Stable, so equally probable parents stay ahead of their children.
        order[1..].sort_by(|&a, &b| nodes[b].prob.total_cmp(&nodes[a].prob));
        order.truncate(budget);
        if order.iter().all(|&n| n < self.drafted) {
            return None;
        }
        let mut step = *tile;
        let mut added = 0;
        let mut rows = vec![0; nodes.len()];
        step.rows = order.len() as i32;
        for (r, &n) in order.iter().enumerate().skip(1) {
            rows[n] = r;
            added |= u64::from(n >= self.drafted) << r;
            let parent = rows[nodes[n].parent];
            let depth = step.depth[parent] as usize + 1;
            step.ids[r] = nodes[n].id;
            step.prob[r] = nodes[n].prob;
            step.parent[r] = parent as i32;
            step.depth[r] = depth as i32;
            step.anc[r] = step.anc[parent];
            step.anc[r][depth..].fill(r as u8);
        }
        Some((step, added))
    }
}

#[cfg(test)]
mod codrafter_tests {
    use super::*;

    /// `(parent, token, probability)` rows after the anchor, most probable first.
    fn tile(rows: &[(i32, i32, f32)]) -> Step {
        let mut step = Step {
            pos: 5,
            rows: rows.len() as i32 + 1,
            ..Default::default()
        };
        for r in 0..STEP_ROWS {
            (step.parent[r], step.anc[r]) = (-1, [r as u8; STEP_ROWS]);
        }
        (step.ids[0], step.prob[0]) = (7, 1.);
        for (i, &(parent, id, prob)) in rows.iter().enumerate() {
            let (r, p) = (i + 1, parent as usize);
            let depth = step.depth[p] as usize + 1;
            (step.parent[r], step.ids[r], step.prob[r]) = (parent, id, prob);
            step.depth[r] = depth as i32;
            step.anc[r] = step.anc[p];
            step.anc[r][depth..].fill(r as u8);
        }
        step
    }

    fn check(step: &Step) {
        let mut seen = std::collections::HashSet::new();
        assert_eq!((step.parent[0], step.depth[0]), (-1, 0));
        for r in 1..step.rows as usize {
            let (p, d) = (step.parent[r] as usize, step.depth[r] as usize);
            assert!(p < r && d == step.depth[p] as usize + 1);
            assert_eq!(step.anc[r][..d], step.anc[p][..d]);
            assert!(step.anc[r][d..].iter().all(|&a| usize::from(a) == r));
            assert!(seen.insert((p, step.ids[r])), "duplicate child at {r}");
        }
        for r in step.rows as usize..STEP_ROWS {
            assert_eq!((step.parent[r], step.depth[r]), (-1, 0));
            assert!(step.anc[r].iter().all(|&a| usize::from(a) == r));
        }
    }

    #[test]
    fn grafts_merge_shared_prefixes_and_replace_the_least_probable_rows() {
        let draft = tile(&[(0, 10, 0.9), (1, 11, 0.6), (0, 20, 0.05), (3, 21, 0.04)]);
        // Shares row 1, then branches off. The budget evicts both improbable rows.
        let mut tree = Graft::new(&draft);
        tree.insert_path(&[10, 30, 31], 0.5, 0.5);
        let (step, added) = tree.finish(&draft, 5).unwrap();
        check(&step);
        assert_eq!(step.ids[..5], [7, 10, 11, 30, 31]);
        assert_eq!((step.parent[3], step.parent[4], added), (1, 3, 0b11000));
        // Nothing new, or nothing probable enough: keep the device's tile.
        let mut same = Graft::new(&draft);
        same.insert_path(&[10, 11], 0.5, 0.5);
        assert!(same.finish(&draft, 5).is_none());
        let mut weak = Graft::new(&draft);
        weak.insert_path(&[40], 0.01, 0.5);
        assert!(weak.finish(&draft, 5).is_none());
    }

    #[test]
    fn grafts_keep_every_tile_invariant() {
        let mut x = 9u64;
        let mut next = |n: u64| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            x % n
        };
        for round in 0..300 {
            let budget = [16, 32, 48, 64][round % 4];
            let mut rows: Vec<(i32, i32, f32)> = Vec::new();
            for r in 0..next(budget as u64) as usize {
                let parent = next(r as u64 + 1) as i32;
                let above = if r == 0 { 1. } else { rows[r - 1].2 };
                rows.push((parent, 100 + r as i32, above * (0.5 + next(500) as f32 / 1000.)));
            }
            let draft = tile(&rows);
            check(&draft);
            let mut tree = Graft::new(&draft);
            for _ in 0..next(5) {
                let path: Vec<u32> = (0..next(63) + 1).map(|_| 100 + next(6) as u32).collect();
                tree.insert_path(&path, next(1001) as f32 / 1000., 0.9 + next(101) as f32 / 1000.);
            }
            if let Some((step, added)) = tree.finish(&draft, budget) {
                check(&step);
                assert!(step.rows as usize <= budget && added != 0 && added & 1 == 0);
                assert_eq!((step.pos, step.ids[0]), (5, 7));
            }
        }
    }

    #[test]
    fn long_repeats_are_copied_across_turns_and_from_the_workspace() {
        let text: Vec<u32> = (0..100).map(|i| 1000 + i * 7).collect();
        let prompt = [&text[..], &[1, 2, 3], &text[..20]].concat();
        let mut c = Codrafter::new(&[], None, false);
        c.push_prompt(&prompt);
        assert_eq!(c.propose(&prompt, 63).unwrap(), &text[20..83]);
        assert_eq!(c.propose(&prompt, 15).unwrap(), &text[20..35]);
        assert!(c.propose(&prompt, 0).is_none());
        // Newer, shorter matches don't hide the longest one.
        let decoys: Vec<u32> = (0..9).flat_map(|i| [text[18], text[19], 300 + i]).collect();
        let noisy = [&text[..], &decoys, &text[..20]].concat();
        let mut c = Codrafter::new(&[], None, false);
        c.push_prompt(&noisy);
        assert_eq!(c.propose(&noisy, 63).unwrap(), &text[20..83]);
        // A two-token match only joins the assistant's tree.
        let short = [&prompt[..103], &[5], &text[50..52]].concat();
        let mut c = Codrafter::new(&[], None, false);
        c.push_prompt(&short);
        assert!(c.propose(&short, 31).is_none() && c.grafts());
        assert_eq!(c.quotes[0].tokens[..3], text[52..55]);

        // The next prompt drops the reply but can still quote it.
        let reply: Vec<u32> = (0..80).map(|i| 5000 + i * 3).collect();
        let mut c = Codrafter::new(&[], None, true);
        c.push_prompt(&[1, 2, 3]);
        reply.iter().for_each(|&id| c.push(id));
        let old = [&[1, 2, 3], &reply[..]].concat();
        c.rebase(&old, &[1, 2, 3]);
        let quote = [&[1, 2, 3, 4], &reply[..12]].concat();
        c.push_prompt(&quote[3..]);
        assert_eq!(c.propose(&quote, 63).unwrap(), &reply[12..75]);
        // Another conversation can't.
        c.rebase(&quote, &[9, 9]);
        c.push_prompt(&quote);
        assert!(c.propose(&quote, 63).is_none());
        assert!(c.suffix.online().is_empty() && c.calib.is_some());

        let index = Arc::new(WorkspaceSuffixIndex::build(&[text.clone(), reply.clone()]));
        let mut c = Codrafter::new(&[], Some(index), false);
        c.push_prompt(&text[30..46]);
        assert_eq!(c.propose(&text[30..46], 47).unwrap(), &text[46..93]);
        c.rebase(&[], &[]);
        c.push_prompt(&reply[..16]);
        assert_eq!(c.propose(&reply[..16], 31).unwrap(), &reply[16..47]);
    }

    #[test]
    fn wrong_quotes_and_corrections_change_the_trust() {
        let text: Vec<u32> = (0..60).map(|i| 1000 + i * 7).collect();
        let mut context = [&text[..], &text[..20]].concat();
        let mut c = Codrafter::new(&[], None, true);
        c.push_prompt(&context);
        let mut copies = 0;
        for i in 0..12 {
            copies += usize::from(c.propose(&context, 31).is_some());
            let mut step = tile(&[(0, 5, 0.5)]);
            step.pos = context.len() as i32 - 1;
            step.ids[0] = context[context.len() - 1] as i32;
            // The assistant drafts 5, the quote is stale and the target says something new.
            context.push(800 + i);
            let round = Tile {
                step,
                path: vec![0],
                lookup: false,
                grafts: 0,
                offset: 0,
            };
            c.observe(&round, &context);
            context.extend(&text[..20]);
            c.push_prompt(&context[context.len() - 21..]);
        }
        assert!((1..6).contains(&copies), "{copies}");
        // The same rejection now yields corrections under the anchor.
        let mut step = tile(&[(0, 5, 0.5)]);
        step.ids[0] = context[context.len() - 1] as i32;
        c.quotes.clear();
        let (tree, added) = c.graft(&step, 16, &context).unwrap();
        check(&tree);
        let row = added.trailing_zeros() as usize;
        assert!((800..812).contains(&tree.ids[row]) && tree.parent[row] == 0);
    }
}

#[test]
#[ignore = "requires GB10, MUSE_GLIMMER_DIR and MUSE_GLIMMER_ASSISTANT"]
fn muse_glimmer_wide_taps_match_short_tiles_across_assistant_ring_wrap() {
    let dir = std::env::var_os("MUSE_GLIMMER_DIR").unwrap();
    let assistant = std::env::var_os("MUSE_GLIMMER_ASSISTANT").unwrap();
    let mut engine = MuseGlimmerEngine::load_with_dflash2(
        Path::new(&dir),
        CudaContext::primary(&bare_cuda::CudaDevice::get(0).unwrap()).unwrap(),
        &MemoryGuard::new(Default::default()),
        PREFILL,
        Path::new(&assistant),
        0,
    )
    .unwrap();
    let prompt: Vec<u32> = (0..PREFILL as u32).map(|i| 43 + 131 * i).collect();
    // Keep target positions contiguous from zero, but project these taps
    // across the assistant wrap. Target corrections can mask bad draft KV.
    // Cross the boundary within a launch at every tested width.
    let before_wrap = PREFILL / 2 - 1;
    let mut capture = |width| {
        for (i, tokens) in prompt.chunks(width).enumerate() {
            let pos = i * width;
            if width > DRAFT_B {
                engine.forward_wide(tokens, pos as u32, false).unwrap();
            } else {
                engine.begin(pos, tokens).unwrap();
                engine.forward(Some(pos), width as u32).unwrap();
            }
            let draft = engine.draft.as_ref().unwrap();
            draft
                .context(&engine, Some(DC - before_wrap + pos), width)
                .unwrap();
        }
        let mut result = Vec::new();
        for layer in &engine.draft.as_ref().unwrap().layers {
            for ptr in [layer.k, layer.v] {
                for (slot, rows) in [(DC - before_wrap, before_wrap), (0, PREFILL - before_wrap)] {
                    let src = ptr + (slot * DH * 2) as u64;
                    let mut data = vec![0; rows * DH * 2];
                    bare_cuda::copy_from_device_on_stream(&mut data, src, &engine.stream).unwrap();
                    // Clear the reference so a missing wide write cannot pass.
                    bare_cuda::copy_to_device_sync(src, &vec![0; data.len()]).unwrap();
                    result.push(data);
                }
            }
        }
        result
    };
    let narrow = capture(8);
    for width in [32, 64, 128, PREFILL] {
        for (i, (a, b)) in narrow.iter().zip(capture(width)).enumerate() {
            assert!(
                a == &b,
                "assistant KV mismatch at width {width}, layer {}, part {}",
                i / 4,
                i % 4
            );
        }
    }
}
