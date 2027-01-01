use std::collections::HashMap;
use std::time::{SystemTime, UNIX_EPOCH};

#[derive(Debug, Clone)]
pub struct SamplingParams {
    pub temperature: f32,
    pub top_p: f32,
    /// Keep only the `top_k` most likely tokens before `top_p`; `0` disables it.
    pub top_k: usize,
    /// Keep tokens with `p >= min_p * max_p` after temperature / `top_k`; `0.0` disables it.
    pub min_p: f32,
    /// Subtracted from the logit of every token already generated (OpenAI / vLLM semantics).
    pub presence_penalty: f32,
    /// Divides positive and multiplies negative logits of every token already seen in the
    /// prompt or the output (HF / vLLM semantics); `1.0` disables it.
    pub repetition_penalty: f32,
    pub seed: Option<u64>,
    pub stop: Vec<String>,
}

impl Default for SamplingParams {
    fn default() -> Self {
        Self {
            temperature: 0.0,
            top_p: 1.0,
            top_k: 0,
            min_p: 0.0,
            presence_penalty: 0.0,
            repetition_penalty: 1.0,
            seed: None,
            stop: Vec::new(),
        }
    }
}

impl SamplingParams {
    /// True only for the plain argmax fast path: temperature zero and no penalty that could
    /// move the argmax. `top_k` never changes the argmax, so it keeps the fast path.
    /// Penalized greedy decoding reports `false` and goes through the logits path, where
    /// [`SamplingParams::probs`] returns a one-hot distribution on the penalized argmax.
    pub fn is_greedy(&self) -> bool {
        self.temperature <= 0.0 && !self.has_penalties()
    }

    /// Whether repetition or presence penalties are active.
    pub fn has_penalties(&self) -> bool {
        self.presence_penalty != 0.0 || self.repetition_penalty != 1.0
    }

    /// Whether any logit processing beyond temperature / `top_p` is requested.
    pub fn has_logit_processing(&self) -> bool {
        self.top_k > 0 || self.has_penalties() || self.min_p > 0.0
    }

    /// Token history used by penalties; empty and free when penalties are off.
    pub fn history(&self, context: &[u32]) -> TokenHistory {
        TokenHistory::new(self.has_penalties(), context)
    }

    /// The target distribution after penalties, `top_k`, temperature, `min_p` and `top_p`.
    /// `pending` are tokens appended after `history` (e.g. accepted draft tokens in a
    /// speculative verify block) and count as generated output. With default penalties,
    /// `top_k` and `min_p` this is bit-identical to [`logits_to_probs`]. At temperature zero it is a
    /// one-hot distribution on [`penalized_argmax`].
    pub fn probs(&self, logits: &[f32], unpadded_vocab: usize, history: &TokenHistory, pending: &[u32]) -> Vec<f32> {
        let n = unpadded_vocab.min(logits.len());
        if self.temperature <= 0.0 {
            let mut probs = vec![0.0f32; n];
            if n > 0 {
                probs[penalized_argmax(logits, n, self, history, pending) as usize] = 1.0;
            }
            return probs;
        }
        if !self.has_logit_processing() {
            return logits_to_probs(logits, n, self.temperature, self.top_p);
        }
        let mut buf = logits[..n].to_vec();
        if self.has_penalties() {
            apply_penalties(&mut buf, history, pending, self.presence_penalty, self.repetition_penalty);
        }
        apply_top_k(&mut buf, self.top_k);
        let mut probs = Vec::new();
        logits_to_probs_into(
            &buf,
            n,
            self.temperature,
            self.min_p,
            self.top_p,
            &mut probs,
            &mut Vec::new(),
        );
        probs
    }

    /// Samples the next token with [`SamplingParams::probs`].
    pub fn sample(&self, logits: &[f32], unpadded_vocab: usize, history: &TokenHistory, rng: &mut Rng) -> u32 {
        sample_from_probs(&self.probs(logits, unpadded_vocab, history, &[]), rng)
    }

    /// Temperature used to draw a speculative draft proposal.
    ///
    /// Greedy and non-finite temperatures stay unchanged so `T = 0` EXACT pins
    /// keep the argmax path. Positive temperatures are scaled by
    /// [`configured_draft_temp_scale`] and floored at `1e-5`. Target verification
    /// still uses the unmodified [`SamplingParams::temperature`].
    pub fn draft_proposal_temperature(&self) -> f32 {
        if self.temperature <= 0.0 || !self.temperature.is_finite() {
            self.temperature
        } else {
            (self.temperature * configured_draft_temp_scale(self.seed.is_some())).max(1e-5)
        }
    }

    /// Sampling parameters for a speculative draft proposal.
    ///
    /// Only [`SamplingParams::temperature`] may change; `top_p`, `top_k`, `min_p`,
    /// penalties, `seed`, and `stop` stay identical so the reported proposal `q`
    /// is the exact cooled distribution used for the draw.
    pub fn draft_proposal_params(&self) -> SamplingParams {
        let mut params = self.clone();
        params.temperature = self.draft_proposal_temperature();
        params
    }
}

/// Default unseeded draft-proposal temperature scale (`alpha = 0.85`).
pub const DEFAULT_DRAFT_TEMP_SCALE: f32 = 0.85;
/// Environment override for the draft-proposal temperature scale.
pub const DRAFT_TEMP_SCALE_ENV: &str = "BARE_DRAFT_TEMP_SCALE";

/// Parses a draft temperature scale. Accepts finite values in `(0.0, 2.0]`.
pub fn parse_draft_temp_scale(raw: &str) -> Result<f32, String> {
    let trimmed = raw.trim();
    let value: f32 = trimmed.parse().map_err(|_| {
        format!("{DRAFT_TEMP_SCALE_ENV} must be a finite number in (0.0, 2.0], got {raw:?}")
    })?;
    if !value.is_finite() || value <= 0.0 || value > 2.0 {
        return Err(format!(
            "{DRAFT_TEMP_SCALE_ENV} must be a finite number in (0.0, 2.0], got {raw:?}"
        ));
    }
    Ok(value)
}

/// Reads [`DRAFT_TEMP_SCALE_ENV`]. Unset or empty values yield `Ok(None)`.
pub fn validate_draft_temp_scale_env() -> Result<Option<f32>, String> {
    match std::env::var(DRAFT_TEMP_SCALE_ENV) {
        Err(std::env::VarError::NotPresent) => Ok(None),
        Err(std::env::VarError::NotUnicode(_)) => {
            Err(format!("{DRAFT_TEMP_SCALE_ENV} must be valid UTF-8"))
        }
        Ok(raw) if raw.trim().is_empty() => Ok(None),
        Ok(raw) => parse_draft_temp_scale(&raw).map(Some),
    }
}

/// Configured draft temperature scale.
///
/// A valid [`DRAFT_TEMP_SCALE_ENV`] wins. Otherwise seeded requests keep `1.0`
/// so deterministic `--seed` pins stay unchanged, and unseeded requests use
/// [`DEFAULT_DRAFT_TEMP_SCALE`].
pub fn configured_draft_temp_scale(seeded: bool) -> f32 {
    match validate_draft_temp_scale_env() {
        Ok(Some(scale)) => scale,
        _ => {
            if seeded {
                1.0
            } else {
                DEFAULT_DRAFT_TEMP_SCALE
            }
        }
    }
}

/// Serializes tests that read or mutate [`DRAFT_TEMP_SCALE_ENV`].
#[cfg(test)]
pub(crate) static DRAFT_TEMP_SCALE_TEST_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

#[cfg(test)]
pub(crate) fn draft_temp_scale_test_lock() -> std::sync::MutexGuard<'static, ()> {
    DRAFT_TEMP_SCALE_TEST_LOCK.lock().unwrap_or_else(|poisoned| poisoned.into_inner())
}

/// Restores [`DRAFT_TEMP_SCALE_ENV`] when dropped.
#[cfg(test)]
pub(crate) struct DraftTempScaleEnvGuard {
    previous: Option<String>,
}

#[cfg(test)]
impl DraftTempScaleEnvGuard {
    pub(crate) fn set(value: Option<&str>) -> Self {
        let previous = std::env::var(DRAFT_TEMP_SCALE_ENV).ok();
        match value {
            Some(v) => std::env::set_var(DRAFT_TEMP_SCALE_ENV, v),
            None => std::env::remove_var(DRAFT_TEMP_SCALE_ENV),
        }
        Self { previous }
    }
}

#[cfg(test)]
impl Drop for DraftTempScaleEnvGuard {
    fn drop(&mut self) {
        match &self.previous {
            Some(v) => std::env::set_var(DRAFT_TEMP_SCALE_ENV, v),
            None => std::env::remove_var(DRAFT_TEMP_SCALE_ENV),
        }
    }
}

/// Monte Carlo stats for cooled-draft speculative rejection sampling.
#[cfg(test)]
pub(crate) struct CooledDraftMcStats {
    pub tv: f64,
    pub accept_rate: f64,
}

/// Draws `trials` speculative rejection samples with a cooled draft proposal.
///
/// Target verification uses the unmodified `temperature`. The draft proposal
/// uses [`SamplingParams::draft_proposal_params`] after installing `scale` in
/// [`DRAFT_TEMP_SCALE_ENV`]. The caller must hold [`draft_temp_scale_test_lock`].
#[cfg(test)]
pub(crate) fn measure_cooled_draft_rejection(
    target_logits: &[f32],
    draft_logits: &[f32],
    temperature: f32,
    scale: f32,
    trials: usize,
    seed: u64,
) -> CooledDraftMcStats {
    let _env = DraftTempScaleEnvGuard::set(Some(&format!("{scale:.2}")));
    let n = target_logits.len().min(draft_logits.len());
    let target = SamplingParams { temperature, seed: None, ..Default::default() };
    let p = target.probs(target_logits, n, &TokenHistory::default(), &[]);
    let draft = target.draft_proposal_params();
    let q = draft.probs(draft_logits, n, &TokenHistory::default(), &[]);
    let mut rng = Rng::from_seed(Some(seed));
    let mut counts = vec![0usize; n];
    let mut accepted = 0usize;
    for _ in 0..trials {
        let candidate = sample_from_probs(&q, &mut rng);
        let idx = candidate as usize;
        let token = if q[idx] > 0.0 && rng.next_f32() * q[idx] < p[idx] {
            accepted += 1;
            candidate
        } else {
            sample_residual(&p, &q, &mut rng)
        };
        counts[token as usize] += 1;
    }
    let mut tv = 0.0f64;
    for i in 0..n {
        tv += (counts[i] as f64 / trials as f64 - f64::from(p[i])).abs();
    }
    CooledDraftMcStats { tv: 0.5 * tv, accept_rate: accepted as f64 / trials as f64 }
}

/// Shared synthetic logits and assertions for cooled-draft exactness tests.
#[cfg(test)]
pub(crate) fn assert_cooled_draft_rejection_exactness(label: &str) {
    let target_logits = [3.2f32, 2.4, 1.6, 0.9, 0.2, -0.4, -1.1, -1.8];
    let draft_logits = [1.4f32, 1.1, 0.8, 0.5, 0.15, -0.15, -0.45, -0.8];
    let trials = 200_000;
    let baseline = measure_cooled_draft_rejection(&target_logits, &draft_logits, 1.0, 1.0, trials, 42);
    for scale in [0.85f32, 0.60] {
        let stats = measure_cooled_draft_rejection(&target_logits, &draft_logits, 1.0, scale, trials, 42);
        eprintln!(
            "{label} scale={scale:.2} TV={:.6} accept={:.6} baseline_accept={:.6}",
            stats.tv, stats.accept_rate, baseline.accept_rate
        );
        assert!(
            stats.tv < 0.008,
            "{label} scale={scale:.2} TV={} exceeds 0.008",
            stats.tv
        );
        assert!(
            stats.accept_rate > baseline.accept_rate,
            "{label} scale={scale:.2} accept={} is not higher than scale=1.0 accept={}",
            stats.accept_rate,
            baseline.accept_rate
        );
    }
}

/// Tokens seen so far, for repetition (prompt + output) and presence (output) penalties.
/// Disabled histories ignore every push so default sampling does no extra work.
#[derive(Debug, Clone, Default)]
pub struct TokenHistory {
    enabled: bool,
    /// token -> whether it appeared in the generated output.
    seen: HashMap<u32, bool>,
}

impl TokenHistory {
    pub fn new(enabled: bool, prompt: &[u32]) -> Self {
        let mut h = Self { enabled, seen: HashMap::new() };
        if enabled {
            for &t in prompt {
                h.seen.entry(t).or_insert(false);
            }
        }
        h
    }

    pub fn is_enabled(&self) -> bool {
        self.enabled
    }

    /// Records one generated token.
    pub fn push(&mut self, token: u32) {
        if self.enabled {
            self.seen.insert(token, true);
        }
    }

    /// Penalty state of `token`: `0` unseen (or disabled), `1` prompt only, `2` generated.
    pub fn state(&self, token: u32) -> u8 {
        match self.seen.get(&token) {
            None => 0,
            Some(false) => 1,
            Some(true) => 2,
        }
    }

    pub fn extend(&mut self, tokens: &[u32]) {
        for &t in tokens {
            self.push(t);
        }
    }

    /// Returns `(enabled, prompt_only, generated)` with both token lists sorted ascending.
    /// Both lists are empty when `!self.enabled`.
    pub fn snapshot_tokens(&self) -> (bool, Vec<u32>, Vec<u32>) {
        if !self.enabled {
            return (false, Vec::new(), Vec::new());
        }
        let mut prompt_only = Vec::new();
        let mut generated = Vec::new();
        for (&tok, &in_output) in &self.seen {
            if in_output {
                generated.push(tok);
            } else {
                prompt_only.push(tok);
            }
        }
        prompt_only.sort_unstable();
        generated.sort_unstable();
        (true, prompt_only, generated)
    }

    /// Restores a `TokenHistory` from a snapshot produced by [`Self::snapshot_tokens`].
    /// Rejects non-empty slices when `!enabled`, duplicates within either slice, and any
    /// token appearing in both `prompt_only` and `generated`.
    pub fn from_snapshot(enabled: bool, prompt_only: &[u32], generated: &[u32]) -> Result<Self, String> {
        if !enabled {
            if !prompt_only.is_empty() || !generated.is_empty() {
                return Err("disabled token history snapshot must be empty".into());
            }
            return Ok(Self { enabled: false, seen: HashMap::new() });
        }
        let mut seen = HashMap::with_capacity(prompt_only.len() + generated.len());
        for &tok in prompt_only {
            if seen.insert(tok, false).is_some() {
                return Err(format!("duplicate token {tok} in prompt_only snapshot"));
            }
        }
        for &tok in generated {
            match seen.insert(tok, true) {
                None => {}
                Some(true) => return Err(format!("duplicate token {tok} in generated snapshot")),
                Some(false) => {
                    return Err(format!("token {tok} appears in both prompt_only and generated snapshots"));
                }
            }
        }
        Ok(Self { enabled: true, seen })
    }
}

/// Applies the repetition penalty to every token in `history` / `pending` (positive logits
/// divided, negative multiplied) and then subtracts `presence` from every generated token.
pub fn apply_penalties(logits: &mut [f32], history: &TokenHistory, pending: &[u32], presence: f32, repetition: f32) {
    let n = logits.len();
    let rep = |v: f32| if v > 0.0 { v / repetition } else { v * repetition };
    let use_rep = repetition != 1.0;
    for (&t, &in_output) in &history.seen {
        let t = t as usize;
        if t >= n {
            continue;
        }
        let mut v = logits[t];
        if use_rep {
            v = rep(v);
        }
        if in_output {
            v -= presence;
        }
        logits[t] = v;
    }
    for (i, &t) in pending.iter().enumerate() {
        if (t as usize) >= n || pending[..i].contains(&t) {
            continue;
        }
        let v = &mut logits[t as usize];
        match history.seen.get(&t) {
            Some(true) => {}
            Some(false) => *v -= presence,
            None => {
                if use_rep {
                    *v = rep(*v);
                }
                *v -= presence;
            }
        }
    }
}

/// Masks every logit below the `k`-th largest to `-inf`; `k == 0` or `k >= len` is a no-op.
pub fn apply_top_k(logits: &mut [f32], k: usize) {
    apply_top_k_with(logits, k, &mut Vec::new());
}

/// [`apply_top_k`] with a caller-owned selection buffer.
fn apply_top_k_with(logits: &mut [f32], k: usize, sorted: &mut Vec<f32>) {
    if k == 0 || k >= logits.len() {
        return;
    }
    sorted.clear();
    sorted.extend(logits.iter().map(|&v| if v.is_nan() { f32::NEG_INFINITY } else { v }));
    let (_, kth, _) = sorted.select_nth_unstable_by(k - 1, |a, b| b.total_cmp(a));
    let threshold = *kth;
    // Keep exactly k: everything strictly above the threshold, then ties in index order.
    let above = logits.iter().filter(|&&v| v > threshold).count();
    let mut ties_left = k - above;
    for v in logits.iter_mut() {
        if *v > threshold {
            continue;
        }
        if *v == threshold && ties_left > 0 {
            ties_left -= 1;
        } else {
            *v = f32::NEG_INFINITY;
        }
    }
}

/// Argmax over `logits[..unpadded_vocab]` after repetition / presence penalties.
/// First index wins ties, like the plain greedy argmax.
pub fn penalized_argmax(logits: &[f32], unpadded_vocab: usize, params: &SamplingParams, history: &TokenHistory, pending: &[u32]) -> u32 {
    let n = unpadded_vocab.min(logits.len());
    if !params.has_penalties() {
        return first_argmax(&logits[..n]);
    }
    let mut buf = logits[..n].to_vec();
    apply_penalties(&mut buf, history, pending, params.presence_penalty, params.repetition_penalty);
    first_argmax(&buf)
}

/// Fast zero-dependency SplitMix64 PRNG.
#[derive(Debug, Clone)]
pub struct Rng {
    state: u64,
}

impl Rng {
    pub fn from_seed(seed: Option<u64>) -> Self {
        let s = seed.unwrap_or_else(|| {
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map(|d| d.as_nanos() as u64)
                .unwrap_or(0x9e37_79b9_7f4a_7c15)
        });
        Self {
            state: if s == 0 { 0x9e37_79b9_7f4a_7c15 } else { s },
        }
    }

    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    /// Uniform f32 in [0.0, 1.0).
    pub fn next_f32(&mut self) -> f32 {
        let bits = (self.next_u64() >> 40) as u32;
        (bits as f32) * (1.0 / ((1u32 << 24) as f32))
    }

    /// Returns the raw internal SplitMix64 state for deterministic checkpointing.
    pub fn raw_state(&self) -> u64 {
        self.state
    }

    /// Restores an `Rng` from a previously captured raw SplitMix64 state.
    pub fn from_raw_state(state: u64) -> Self {
        Self { state }
    }
}

/// Converts raw logits `[0..unpadded_vocab]` into a normalized probability distribution
/// using temperature scaling and optional nucleus (`top_p`) filtering.
pub fn logits_to_probs(logits: &[f32], unpadded_vocab: usize, temperature: f32, top_p: f32) -> Vec<f32> {
    let mut probs = Vec::new();
    logits_to_probs_into(logits, unpadded_vocab, temperature, 0.0, top_p, &mut probs, &mut Vec::new());
    probs
}

/// Keep tokens with `p >= min_p * max_p` and renormalize. `min_p <= 0` is a no-op.
pub fn apply_min_p(probs: &mut [f32], min_p: f32) {
    if min_p <= 0.0 || probs.is_empty() {
        return;
    }
    let mut max_p = 0.0f32;
    for &p in probs.iter() {
        if p > max_p {
            max_p = p;
        }
    }
    if max_p <= 0.0 {
        return;
    }
    let thresh = min_p * max_p;
    let mut sum = 0.0f32;
    for p in probs.iter_mut() {
        if *p < thresh {
            *p = 0.0;
        } else {
            sum += *p;
        }
    }
    if sum > 0.0 {
        let inv = 1.0 / sum;
        for p in probs.iter_mut() {
            *p *= inv;
        }
    }
}

/// [`logits_to_probs`] into caller-owned buffers (`probs` is resized to the vocabulary).
fn logits_to_probs_into(
    logits: &[f32],
    unpadded_vocab: usize,
    temperature: f32,
    min_p: f32,
    top_p: f32,
    probs: &mut Vec<f32>,
    candidates: &mut Vec<(usize, f32)>,
) {
    let n = unpadded_vocab.min(logits.len());
    probs.clear();
    probs.resize(n, 0.0);
    if n == 0 {
        return;
    }

    let temp = temperature.max(1e-6);
    let inv_t = 1.0f32 / temp;
    let mut max_v = f32::NEG_INFINITY;
    for &v in &logits[..n] {
        if v.is_finite() && v > max_v {
            max_v = v;
        }
    }

    let mut sum = 0.0f64;
    for i in 0..n {
        let v = logits[i];
        if v.is_finite() {
            let e = ((v - max_v) * inv_t).exp();
            probs[i] = e;
            sum += e as f64;
        }
    }
    if sum <= 0.0 {
        probs[0] = 1.0;
        return;
    }
    let inv_sum = (1.0 / sum) as f32;
    for p in probs.iter_mut() {
        *p *= inv_sum;
    }
    apply_min_p(probs, min_p);

    // top_p <= 0 keeps only the most likely token (nearly greedy), never the whole vocabulary.
    if top_p < 1.0 {
        candidates.clear();
        candidates.extend(
            probs.iter().enumerate().filter_map(|(i, &p)| if p > 1e-7 { Some((i, p)) } else { None }),
        );
        if candidates.is_empty() {
            let mut best_i = 0usize;
            let mut best_p = -1.0f32;
            for (i, &p) in probs.iter().enumerate() {
                if p > best_p {
                    best_p = p;
                    best_i = i;
                }
            }
            probs.fill(0.0);
            probs[best_i] = 1.0;
            return;
        }
        candidates.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        let mut cum = 0.0f32;
        let mut keep = 0usize;
        for (idx, &(_, p)) in candidates.iter().enumerate() {
            cum += p;
            keep = idx + 1;
            if cum >= top_p {
                break;
            }
        }
        probs.fill(0.0);
        let kept_sum: f32 = candidates[..keep].iter().map(|&(_, p)| p).sum();
        let norm = if kept_sum > 0.0 { 1.0 / kept_sum } else { 1.0 };
        for &(tok, p) in &candidates[..keep] {
            probs[tok] = p * norm;
        }
    }
}

pub fn sample_from_probs(probs: &[f32], rng: &mut Rng) -> u32 {
    let u = rng.next_f32();
    let mut cum = 0.0f32;
    let mut last_nonzero = 0usize;
    for (i, &p) in probs.iter().enumerate() {
        if p > 0.0 {
            last_nonzero = i;
            cum += p;
            if u < cum {
                return i as u32;
            }
        }
    }
    last_nonzero as u32
}

/// Samples from `norm(max(0, p - q))` for lossless speculative rejection sampling.
pub fn sample_residual(p: &[f32], q: &[f32], rng: &mut Rng) -> u32 {
    let n = p.len().min(q.len());
    let mut sum = 0.0f64;
    for i in 0..n {
        let diff = p[i] - q[i];
        if diff > 0.0 {
            sum += diff as f64;
        }
    }
    if sum <= 1e-12 {
        return sample_from_probs(p, rng);
    }
    let target = (rng.next_f32() as f64) * sum;
    let mut cum = 0.0f64;
    let mut last_pos = 0usize;
    for i in 0..n {
        let diff = p[i] - q[i];
        if diff > 0.0 {
            last_pos = i;
            cum += diff as f64;
            if target < cum {
                return i as u32;
            }
        }
    }
    last_pos as u32
}

/// Checks if `text` ends with any configured stop sequence; returns the byte index to truncate at.
pub fn find_stop_suffix(text: &str, stops: &[String]) -> Option<usize> {
    let mut best: Option<usize> = None;
    for s in stops {
        if !s.is_empty() && text.ends_with(s.as_str()) {
            let cut = text.len() - s.len();
            best = Some(match best {
                Some(prev) => prev.min(cut),
                None => cut,
            });
        }
    }
    best
}

/// A suffix copy has q = delta(candidate). Accept with probability p[candidate].
/// On rejection the normalized positive part of p-q is p conditioned on
/// excluding candidate. Thus each other i has mass (1-p[c]) p[i]/(1-p[c]).
/// Normalize in f64 since the stored f32 probabilities need not sum to one.
pub fn sample_fixed_proposal(p: &[f32], candidate: u32, rng: &mut Rng) -> u32 {
    let c = candidate as usize;
    let mass = f64::from(p[c]);
    let rest: f64 = p.iter().enumerate().filter(|&(i, _)| i != c)
        .map(|(_, &v)| f64::from(v)).sum();
    if rest == 0.0 || f64::from(rng.next_f32()) * (mass + rest) < mass {
        return candidate;
    }
    let mut u = f64::from(rng.next_f32()) * rest;
    for (i, &prob) in p.iter().enumerate() {
        if i != c {
            u -= f64::from(prob);
            if u < 0.0 {
                return i as u32;
            }
        }
    }
    unreachable!("positive residual mass")
}

/// Most candidates a sparse drafter proposal carries (the DFlash2 selector's top 16).
pub const SPARSE_PROPOSAL_CAP: usize = 16;

/// A drafter proposal `q` with at most [`SPARSE_PROPOSAL_CAP`] non-zero entries, stored
/// inline so sampled drafting never materializes a vocabulary-sized vector. Every token
/// not listed has `q = 0`.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct SparseProposal {
    len: u8,
    ids: [u32; SPARSE_PROPOSAL_CAP],
    probs: [f32; SPARSE_PROPOSAL_CAP],
}

impl SparseProposal {
    /// Adds `prob` to `token`; non-positive (or NaN) mass is ignored. Returns `false` when
    /// a new token does not fit.
    pub fn push(&mut self, token: u32, prob: f32) -> bool {
        if prob.is_nan() || prob <= 0.0 {
            return true;
        }
        let len = self.len as usize;
        if let Some(i) = self.ids[..len].iter().position(|&t| t == token) {
            self.probs[i] += prob;
            return true;
        }
        if len == SPARSE_PROPOSAL_CAP {
            return false;
        }
        self.ids[len] = token;
        self.probs[len] = prob;
        self.len += 1;
        true
    }

    pub fn len(&self) -> usize {
        self.len as usize
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// `(token, q)` pairs in insertion order.
    pub fn iter(&self) -> impl Iterator<Item = (u32, f32)> + '_ {
        self.ids[..self.len()].iter().copied().zip(self.probs[..self.len()].iter().copied())
    }

    /// `q(token)`; zero for every token not in the proposal.
    pub fn prob_of(&self, token: u32) -> f32 {
        self.iter().find_map(|(t, p)| (t == token).then_some(p)).unwrap_or(0.0)
    }

    /// The proposal as a dense vector of length `n` (tests and dense legacy callers).
    pub fn to_dense(&self, n: usize) -> Vec<f32> {
        let mut q = vec![0.0f32; n];
        for (t, p) in self.iter() {
            if let Some(v) = q.get_mut(t as usize) {
                *v = p;
            }
        }
        q
    }

    /// Entries sorted by token id, for merging against a dense target.
    fn sorted(&self) -> ([(u32, f32); SPARSE_PROPOSAL_CAP], usize) {
        let mut out = [(u32::MAX, 0.0f32); SPARSE_PROPOSAL_CAP];
        for (slot, e) in out.iter_mut().zip(self.iter()) {
            *slot = e;
        }
        out[..self.len()].sort_unstable_by_key(|e| e.0);
        (out, self.len())
    }
}

/// Largest `top_k` served by the sparse target path (`O(V)` selection pass, `O(k)` softmax).
pub const SPARSE_TOP_K_MAX: usize = 256;

/// The target distribution `p` of one verified row, dense or sparse. Both forms sample
/// bit-identically to the dense reference functions on the equivalent dense vector.
#[derive(Debug, Clone, Copy)]
pub enum TargetProbs<'a> {
    Dense(&'a [f32]),
    /// Non-zero entries sorted by token id over a vocabulary of `n` tokens.
    Sparse { n: usize, entries: &'a [(u32, f32)] },
}

impl TargetProbs<'_> {
    /// Vocabulary size the distribution is defined over.
    pub fn len(&self) -> usize {
        match *self {
            Self::Dense(p) => p.len(),
            Self::Sparse { n, .. } => n,
        }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// `p(token)`; zero outside the vocabulary.
    pub fn prob(&self, token: u32) -> f32 {
        match *self {
            Self::Dense(p) => p.get(token as usize).copied().unwrap_or(0.0),
            Self::Sparse { entries, .. } => entries
                .binary_search_by_key(&token, |e| e.0)
                .map_or(0.0, |i| entries[i].1),
        }
    }

    /// The distribution as a dense vector (tests).
    pub fn to_dense(&self) -> Vec<f32> {
        match *self {
            Self::Dense(p) => p.to_vec(),
            Self::Sparse { n, entries } => {
                let mut p = vec![0.0f32; n];
                for &(t, v) in entries {
                    p[t as usize] = v;
                }
                p
            }
        }
    }

    /// [`sample_from_probs`].
    pub fn sample(&self, rng: &mut Rng) -> u32 {
        match *self {
            Self::Dense(p) => sample_from_probs(p, rng),
            Self::Sparse { entries, .. } => sample_sparse(entries, rng),
        }
    }

    /// [`sample_fixed_proposal`].
    pub fn sample_fixed(&self, candidate: u32, rng: &mut Rng) -> u32 {
        let entries = match *self {
            Self::Dense(p) => return sample_fixed_proposal(p, candidate, rng),
            Self::Sparse { entries, .. } => entries,
        };
        let mass = f64::from(self.prob(candidate));
        let rest: f64 = entries.iter().filter(|e| e.0 != candidate).map(|e| f64::from(e.1)).sum();
        if rest == 0.0 || f64::from(rng.next_f32()) * (mass + rest) < mass {
            return candidate;
        }
        let mut u = f64::from(rng.next_f32()) * rest;
        for &(i, prob) in entries {
            if i != candidate {
                u -= f64::from(prob);
                if u < 0.0 {
                    return i;
                }
            }
        }
        unreachable!("positive residual mass")
    }

    /// [`sample_residual`] against a sparse proposal: samples `norm(max(0, p - q))`.
    pub fn sample_residual(&self, q: &SparseProposal, rng: &mut Rng) -> u32 {
        match *self {
            Self::Dense(p) => sample_residual_sparse_q(p, q, rng),
            Self::Sparse { entries, .. } => {
                let mut sum = 0.0f64;
                for &(t, pv) in entries {
                    let diff = pv - q.prob_of(t);
                    if diff > 0.0 {
                        sum += diff as f64;
                    }
                }
                if sum <= 1e-12 {
                    return sample_sparse(entries, rng);
                }
                let target = (rng.next_f32() as f64) * sum;
                let mut cum = 0.0f64;
                let mut last_pos = 0u32;
                for &(t, pv) in entries {
                    let diff = pv - q.prob_of(t);
                    if diff > 0.0 {
                        last_pos = t;
                        cum += diff as f64;
                        if target < cum {
                            return t;
                        }
                    }
                }
                last_pos
            }
        }
    }

    /// Speculative verification of `candidate` drawn from `q`: accept with probability
    /// `min(1, p / q)`, else draw from the residual. The result is distributed as `p`.
    pub fn verify(&self, candidate: u32, q: &SparseProposal, rng: &mut Rng) -> u32 {
        let qc = q.prob_of(candidate);
        if qc > 0.0 && rng.next_f32() * qc < self.prob(candidate) {
            candidate
        } else {
            self.sample_residual(q, rng)
        }
    }
}

/// [`sample_from_probs`] over sparse entries sorted by token id.
fn sample_sparse(entries: &[(u32, f32)], rng: &mut Rng) -> u32 {
    let u = rng.next_f32();
    let mut cum = 0.0f32;
    let mut last_nonzero = 0u32;
    for &(i, p) in entries {
        if p > 0.0 {
            last_nonzero = i;
            cum += p;
            if u < cum {
                return i;
            }
        }
    }
    last_nonzero
}

/// [`sample_residual`] with a sparse `q`: identical result to the dense call on
/// `q.to_dense(p.len())`, in `O(V + 16)` without allocating.
pub fn sample_residual_sparse_q(p: &[f32], q: &SparseProposal, rng: &mut Rng) -> u32 {
    let (qs, m) = q.sorted();
    let qs = &qs[..m];
    let walk = |f: &mut dyn FnMut(usize, f32) -> bool| {
        let mut j = 0usize;
        for (i, &pv) in p.iter().enumerate() {
            while j < qs.len() && (qs[j].0 as usize) < i {
                j += 1;
            }
            let qv = if j < qs.len() && qs[j].0 as usize == i { qs[j].1 } else { 0.0 };
            if f(i, pv - qv) {
                return;
            }
        }
    };
    let mut sum = 0.0f64;
    walk(&mut |_, diff| {
        if diff > 0.0 {
            sum += diff as f64;
        }
        false
    });
    if sum <= 1e-12 {
        return sample_from_probs(p, rng);
    }
    let target = (rng.next_f32() as f64) * sum;
    let mut cum = 0.0f64;
    let mut last_pos = 0usize;
    let mut chosen = None;
    walk(&mut |i, diff| {
        if diff > 0.0 {
            last_pos = i;
            cum += diff as f64;
            if target < cum {
                chosen = Some(i);
                return true;
            }
        }
        false
    });
    chosen.unwrap_or(last_pos) as u32
}

/// Top-k ordering key: larger value first, then lower token id (NaN ranks as `-inf`,
/// `-0.0` as `+0.0`, matching [`apply_top_k`]'s IEEE threshold comparisons).
#[derive(Clone, Copy, Debug, PartialEq)]
struct TopKey {
    v: f32,
    idx: u32,
}

impl Eq for TopKey {}

impl Ord for TopKey {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.v.total_cmp(&other.v).then(other.idx.cmp(&self.idx))
    }
}

impl PartialOrd for TopKey {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

/// Reusable buffers for computing target distributions across verify rows, so the
/// sampled speculative path does no per-row vocabulary-sized allocation.
#[derive(Debug, Default)]
pub struct SamplingScratch {
    logits: Vec<f32>,
    sorted: Vec<f32>,
    probs: Vec<f32>,
    cand: Vec<(usize, f32)>,
    heap: std::collections::BinaryHeap<std::cmp::Reverse<TopKey>>,
    sparse: Vec<(u32, f32)>,
}

impl SamplingScratch {
    /// [`SamplingParams::probs`] without per-call allocation. Temperature zero and
    /// `0 < top_k <` [`SPARSE_TOP_K_MAX`] return a sparse distribution built from a single
    /// selection pass and an `O(k)` softmax; `min_p > 0` at positive temperature also
    /// returns sparse when at most [`SPARSE_TOP_K_MAX`] tokens survive the exact
    /// `min_p` filter. Everything else reuses dense buffers. The result is
    /// bit-identical to `params.probs(...)`.
    pub fn target_probs<'s>(
        &'s mut self,
        params: &SamplingParams,
        logits: &[f32],
        unpadded_vocab: usize,
        history: &TokenHistory,
        pending: &[u32],
    ) -> TargetProbs<'s> {
        let n = unpadded_vocab.min(logits.len());
        let Self { logits: buf, sorted, probs, cand, heap, sparse } = self;
        let penalties = params.has_penalties();
        let src: &[f32] = if penalties {
            buf.clear();
            buf.extend_from_slice(&logits[..n]);
            apply_penalties(buf, history, pending, params.presence_penalty, params.repetition_penalty);
            buf
        } else {
            &logits[..n]
        };
        if params.temperature <= 0.0 {
            sparse.clear();
            if n > 0 {
                sparse.push((first_argmax(src), 1.0));
            }
            return TargetProbs::Sparse { n, entries: sparse };
        }
        if params.top_k > 0 && params.top_k <= SPARSE_TOP_K_MAX && params.min_p <= 0.0 {
            sparse_top_k_probs(src, params.top_k, params.temperature, params.top_p, heap, sparse);
            return TargetProbs::Sparse { n, entries: sparse };
        }
        if params.temperature > 0.0 && params.min_p > 0.0 && params.min_p.is_finite() && params.temperature.is_finite() {
            if params.top_k > 0 && params.top_k <= SPARSE_TOP_K_MAX {
                sparse_min_p_top_k(src, params.top_k, params.temperature, params.min_p, params.top_p, heap, sparse);
                return TargetProbs::Sparse { n, entries: sparse };
            }
            if params.top_k == 0 {
                if sparse_min_p_scan(src, n, params.temperature, params.min_p, params.top_p, sparse) {
                    return TargetProbs::Sparse { n, entries: sparse };
                }
            } else {
                // `top_k > SPARSE_TOP_K_MAX`: mask once, then try the sparse
                // `min_p` scan over the masked buffer; the dense fallback below
                // reuses that same masked buffer.
                if !penalties {
                    buf.clear();
                    buf.extend_from_slice(&logits[..n]);
                }
                apply_top_k_with(buf, params.top_k, sorted);
                if sparse_min_p_scan(buf, n, params.temperature, params.min_p, params.top_p, sparse) {
                    return TargetProbs::Sparse { n, entries: sparse };
                }
                logits_to_probs_into(buf, n, params.temperature, params.min_p, params.top_p, probs, cand);
                return TargetProbs::Dense(probs);
            }
        }
        if params.top_k > 0 {
            if !penalties {
                buf.clear();
                buf.extend_from_slice(&logits[..n]);
            }
            apply_top_k_with(buf, params.top_k, sorted);
            logits_to_probs_into(buf, n, params.temperature, params.min_p, params.top_p, probs, cand);
        } else {
            logits_to_probs_into(src, n, params.temperature, params.min_p, params.top_p, probs, cand);
        }
        TargetProbs::Dense(probs)
    }
}

/// First index of the maximum (the plain greedy argmax; `0` when nothing beats `-inf`).
fn first_argmax(l: &[f32]) -> u32 {
    let mut best_i = 0usize;
    let mut best_v = f32::NEG_INFINITY;
    for (i, &v) in l.iter().enumerate() {
        if v > best_v {
            best_v = v;
            best_i = i;
        }
    }
    best_i as u32
}

/// `apply_top_k` + `logits_to_probs` restricted to the `k` survivors: one selection pass
/// over `logits` with a `k`-entry heap, then the reference softmax / `top_p` arithmetic
/// in the same token order, so every probability is bit-identical to the dense path.
fn sparse_top_k_probs(
    logits: &[f32],
    k: usize,
    temperature: f32,
    top_p: f32,
    heap: &mut std::collections::BinaryHeap<std::cmp::Reverse<TopKey>>,
    out: &mut Vec<(u32, f32)>,
) {
    use std::cmp::Reverse;
    heap.clear();
    for (i, &v) in logits.iter().enumerate() {
        let key = TopKey { v: if v.is_nan() { f32::NEG_INFINITY } else { v + 0.0 }, idx: i as u32 };
        if heap.len() < k {
            heap.push(Reverse(key));
        } else if let Some(mut worst) = heap.peek_mut() {
            // Later ids lose ties, so only a strictly larger value displaces the worst.
            if key.v > worst.0.v {
                *worst = Reverse(key);
            }
        }
    }
    out.clear();
    out.extend(heap.drain().map(|Reverse(key)| (key.idx, logits[key.idx as usize])));
    out.sort_unstable_by_key(|e| e.0);
    // `logits_to_probs` over the masked vector: only finite survivors carry mass.
    let n = logits.len();
    let temp = temperature.max(1e-6);
    let inv_t = 1.0f32 / temp;
    let mut max_v = f32::NEG_INFINITY;
    for &(_, v) in out.iter() {
        if v.is_finite() && v > max_v {
            max_v = v;
        }
    }
    out.retain(|e| e.1.is_finite());
    let mut sum = 0.0f64;
    for e in out.iter_mut() {
        let p = ((e.1 - max_v) * inv_t).exp();
        e.1 = p;
        sum += p as f64;
    }
    if sum <= 0.0 {
        out.clear();
        if n > 0 {
            out.push((0, 1.0));
        }
        return;
    }
    let inv_sum = (1.0 / sum) as f32;
    for e in out.iter_mut() {
        e.1 *= inv_sum;
    }
    if top_p < 1.0 {
        // Same filter, stable sort and accumulation order as `logits_to_probs`; `out` is
        // in token order, so the stable sort breaks probability ties by lower token id.
        if !out.iter().any(|e| e.1 > 1e-7) {
            // Unreachable while the maximum carries mass >= 1 / k; mirrors the reference.
            let mut best = (0u32, -1.0f32);
            for &(t, p) in out.iter() {
                if p > best.1 {
                    best = (t, p);
                }
            }
            let best_t = if best.1 > 0.0 { best.0 } else { 0 };
            out.clear();
            out.push((best_t, 1.0));
            return;
        }
        out.retain(|e| e.1 > 1e-7);
        out.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        let mut cum = 0.0f32;
        let mut keep = 0usize;
        for (idx, &(_, p)) in out.iter().enumerate() {
            cum += p;
            keep = idx + 1;
            if cum >= top_p {
                break;
            }
        }
        out.truncate(keep);
        let kept_sum: f32 = out.iter().map(|&(_, p)| p).sum();
        let norm = if kept_sum > 0.0 { 1.0 / kept_sum } else { 1.0 };
        for e in out.iter_mut() {
            e.1 *= norm;
        }
        out.sort_unstable_by_key(|e| e.0);
    }
}

/// Apply `apply_min_p` then `apply_top_p` to sparse entries that already hold
/// the initial normalized probabilities (`exp * inv_sum`, in token-id order),
/// mirroring the dense functions' FP32 arithmetic and accumulation order.
/// Entries below the exact `min_p * max_p` threshold are dropped; the
/// survivors are renormalized with an FP32 sum in token-id order. When
/// `top_p < 1.0` the `> 1e-7` filter, stable descending sort, FP32 cumulative
/// walk and renormalization match `apply_top_p` on the dense vector, whose
/// remaining entries are all zero.
fn sparse_min_p_finish(entries: &mut Vec<(u32, f32)>, n: usize, min_p: f32, top_p: f32) {
    if !entries.is_empty() {
        let mut max_p = 0.0f32;
        for &(_, p) in entries.iter() {
            if p > max_p {
                max_p = p;
            }
        }
        if max_p > 0.0 {
            let thresh = min_p * max_p;
            let mut sum = 0.0f32;
            entries.retain(|e| {
                if e.1 < thresh {
                    false
                } else {
                    sum += e.1;
                    true
                }
            });
            if sum > 0.0 {
                let inv = 1.0 / sum;
                for e in entries.iter_mut() {
                    e.1 *= inv;
                }
            }
        }
    }
    if top_p < 1.0 {
        if !entries.iter().any(|e| e.1 > 1e-7) {
            // Dense `apply_top_p` falls back to its first maximum; with all
            // entries at or below `1e-7` (including the all-zero case left by
            // a `min_p > 1` filter) that is the first such entry, or token 0.
            let mut best = (0u32, -1.0f32);
            for &(t, p) in entries.iter() {
                if p > best.1 {
                    best = (t, p);
                }
            }
            entries.clear();
            if n > 0 {
                entries.push((best.0, 1.0));
            }
            return;
        }
        entries.retain(|e| e.1 > 1e-7);
        entries.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        let mut cum = 0.0f32;
        let mut keep = 0usize;
        for (idx, &(_, p)) in entries.iter().enumerate() {
            cum += p;
            keep = idx + 1;
            if cum >= top_p {
                break;
            }
        }
        entries.truncate(keep);
        let kept_sum: f32 = entries.iter().map(|&(_, p)| p).sum();
        let norm = if kept_sum > 0.0 { 1.0 / kept_sum } else { 1.0 };
        for e in entries.iter_mut() {
            e.1 *= norm;
        }
        entries.sort_unstable_by_key(|e| e.0);
    }
}

/// Sparse `min_p` for `0 < top_k <= SPARSE_TOP_K_MAX`: select the same
/// survivors `apply_top_k` would keep, then run the reference softmax over
/// exactly those finite survivors in token-id order. The FP64 sum over the
/// survivors equals the dense sum over the masked vector (every other entry
/// is `-inf`), so the initial probabilities are bit-identical.
fn sparse_min_p_top_k(
    logits: &[f32],
    k: usize,
    temperature: f32,
    min_p: f32,
    top_p: f32,
    heap: &mut std::collections::BinaryHeap<std::cmp::Reverse<TopKey>>,
    out: &mut Vec<(u32, f32)>,
) {
    use std::cmp::Reverse;
    heap.clear();
    for (i, &v) in logits.iter().enumerate() {
        let key = TopKey { v: if v.is_nan() { f32::NEG_INFINITY } else { v + 0.0 }, idx: i as u32 };
        if heap.len() < k {
            heap.push(Reverse(key));
        } else if let Some(mut worst) = heap.peek_mut() {
            if key.v > worst.0.v {
                *worst = Reverse(key);
            }
        }
    }
    out.clear();
    out.extend(heap.drain().map(|Reverse(key)| (key.idx, logits[key.idx as usize])));
    out.sort_unstable_by_key(|e| e.0);
    let n = logits.len();
    let temp = temperature.max(1e-6);
    let inv_t = 1.0f32 / temp;
    let mut max_v = f32::NEG_INFINITY;
    for &(_, v) in out.iter() {
        if v.is_finite() && v > max_v {
            max_v = v;
        }
    }
    out.retain(|e| e.1.is_finite());
    let mut sum = 0.0f64;
    for e in out.iter_mut() {
        let p = ((e.1 - max_v) * inv_t).exp();
        e.1 = p;
        sum += p as f64;
    }
    if sum <= 0.0 {
        out.clear();
        if n > 0 {
            out.push((0, 1.0));
        }
        return;
    }
    let inv_sum = (1.0 / sum) as f32;
    for e in out.iter_mut() {
        e.1 *= inv_sum;
    }
    sparse_min_p_finish(out, n, min_p, top_p);
}

/// Sparse `min_p` over a full (already `top_k`-masked when needed) logit
/// vector. Returns `false` when more than [`SPARSE_TOP_K_MAX`] tokens pass
/// the exact `min_p` filter, so the caller falls back to the dense path.
///
/// Exactness: the FP64 sum is accumulated over every finite logit in index
/// order, exactly as `logits_to_probs_into` does, so `inv_sum` and every
/// initial probability are bit-identical. The `min_p` filter then uses the
/// same FP32 `min_p * max_p` threshold on those probabilities. A logit
/// cutoff `max_v + temp * ln(min_p)` is used only to skip `exp` calls that
/// are provably below the threshold: the cutoff is lowered by
/// `temp * 1e-3` in log space, far above FP32 rounding in
/// `(v - max_v) * inv_t` and `exp`, so every token that could pass the exact
/// FP32 check is still evaluated with `exp` and filtered exactly.
fn sparse_min_p_scan(
    logits: &[f32],
    n: usize,
    temperature: f32,
    min_p: f32,
    top_p: f32,
    out: &mut Vec<(u32, f32)>,
) -> bool {
    out.clear();
    if n == 0 {
        return true;
    }
    let temp = temperature.max(1e-6);
    let inv_t = 1.0f32 / temp;
    let mut max_v = f32::NEG_INFINITY;
    for &v in &logits[..n] {
        if v.is_finite() && v > max_v {
            max_v = v;
        }
    }
    if !max_v.is_finite() {
        // No finite logit: dense `logits_to_probs_into` returns `probs[0] = 1`.
        out.push((0, 1.0));
        return true;
    }
    let mut sum = 0.0f64;
    for &v in &logits[..n] {
        if v.is_finite() {
            sum += ((v - max_v) * inv_t).exp() as f64;
        }
    }
    if sum <= 0.0 {
        out.push((0, 1.0));
        return true;
    }
    let inv_sum = (1.0 / sum) as f32;
    let thresh = min_p * inv_sum;
    let cutoff_low = (max_v as f64) + (temp as f64) * (min_p as f64).ln() - (temp as f64) * 1e-3;
    for (i, &v) in logits[..n].iter().enumerate() {
        if !v.is_finite() || (v as f64) < cutoff_low {
            continue;
        }
        let p = ((v - max_v) * inv_t).exp() * inv_sum;
        if p < thresh {
            continue;
        }
        out.push((i as u32, p));
        if out.len() > SPARSE_TOP_K_MAX {
            return false;
        }
    }
    sparse_min_p_finish(out, n, min_p, top_p);
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rng_raw_state_round_trips_mid_stream() {
        let mut original = Rng::from_seed(Some(42));
        for _ in 0..17 {
            original.next_u64();
        }
        let state = original.raw_state();
        let mut restored = Rng::from_raw_state(state);
        assert_eq!(restored.raw_state(), state);
        for _ in 0..1000 {
            assert_eq!(original.next_u64(), restored.next_u64());
        }
        for _ in 0..1000 {
            assert_eq!(original.next_f32().to_bits(), restored.next_f32().to_bits());
        }
        assert_eq!(Rng::from_raw_state(0).raw_state(), 0);
        let mut a = Rng::from_raw_state(0);
        let mut b = Rng::from_raw_state(0);
        for _ in 0..1000 {
            assert_eq!(a.next_u64(), b.next_u64());
            assert_eq!(a.next_f32().to_bits(), b.next_f32().to_bits());
        }
    }

    #[test]
    fn token_history_snapshot_round_trips_and_validates() {
        let disabled = TokenHistory::new(false, &[1, 2, 3]);
        assert_eq!(disabled.snapshot_tokens(), (false, Vec::new(), Vec::new()));
        assert!(TokenHistory::from_snapshot(false, &[1], &[]).is_err());
        assert!(TokenHistory::from_snapshot(false, &[], &[2]).is_err());
        let restored_disabled = TokenHistory::from_snapshot(false, &[], &[]).unwrap();
        assert_eq!(restored_disabled.snapshot_tokens(), (false, Vec::new(), Vec::new()));

        let mut history = TokenHistory::new(true, &[9, 3, 7, 3]);
        history.push(7);
        history.push(2);
        assert_eq!(history.snapshot_tokens(), (true, vec![3, 9], vec![2, 7]));

        assert!(TokenHistory::from_snapshot(true, &[1, 1], &[]).is_err());
        assert!(TokenHistory::from_snapshot(true, &[], &[1, 1]).is_err());
        assert!(TokenHistory::from_snapshot(true, &[1], &[1]).is_err());

        let (enabled, prompt_only, generated) = history.snapshot_tokens();
        let restored = TokenHistory::from_snapshot(enabled, &prompt_only, &generated).unwrap();
        assert_eq!(restored.snapshot_tokens(), history.snapshot_tokens());

        let logits = [2.5f32, -1.25, 0.0, -3.5, 1.75, -0.5, 4.0, -2.0, 0.25, -1.0];
        let params = SamplingParams {
            temperature: 0.9,
            presence_penalty: 0.4,
            repetition_penalty: 1.3,
            ..Default::default()
        };
        let mut a = logits.to_vec();
        let mut b = logits.to_vec();
        apply_penalties(&mut a, &history, &[], params.presence_penalty, params.repetition_penalty);
        apply_penalties(&mut b, &restored, &[], params.presence_penalty, params.repetition_penalty);
        assert_eq!(a.iter().map(|v| v.to_bits()).collect::<Vec<_>>(), b.iter().map(|v| v.to_bits()).collect::<Vec<_>>());
        let pa = params.probs(&logits, logits.len(), &history, &[]);
        let pb = params.probs(&logits, logits.len(), &restored, &[]);
        assert_eq!(pa.iter().map(|v| v.to_bits()).collect::<Vec<_>>(), pb.iter().map(|v| v.to_bits()).collect::<Vec<_>>());
    }

    #[test]
    fn top_p_truncation_and_renormalization() {
        let logits = [3.0f32, 2.0, 1.0, -5.0];
        let p = logits_to_probs(&logits, 4, 1.0, 0.85);
        assert!(p[0] > 0.0 && p[1] > 0.0);
        assert_eq!(p[3], 0.0);
        let sum: f32 = p.iter().sum();
        assert!((sum - 1.0).abs() < 1e-5, "sum={sum}");
    }

    #[test]
    fn top_p_zero_keeps_only_the_most_likely_token() {
        let logits = [1.0f32, 3.0, 2.0, 0.5];
        for top_p in [0.0f32, -1.0] {
            assert_eq!(logits_to_probs(&logits, 4, 0.7, top_p), [0.0, 1.0, 0.0, 0.0], "top_p={top_p}");
        }
        let full = logits_to_probs(&logits, 4, 0.7, 1.0);
        assert!(full.iter().all(|&p| p > 0.0));
    }

    fn penalized(top_k: usize, presence: f32, repetition: f32, temperature: f32) -> SamplingParams {
        SamplingParams { temperature, top_k, presence_penalty: presence, repetition_penalty: repetition, ..Default::default() }
    }

    #[test]
    fn defaults_keep_the_greedy_fast_path_and_bit_identical_probs() {
        let d = SamplingParams::default();
        assert!(d.is_greedy());
        assert!(!d.has_penalties() && !d.has_logit_processing());
        assert!(!d.history(&[1, 2, 3]).is_enabled());
        // top_k alone never moves the argmax, so greedy stays on the fast path.
        assert!(penalized(5, 0.0, 1.0, 0.0).is_greedy());
        assert!(!penalized(0, 0.5, 1.0, 0.0).is_greedy());
        assert!(!penalized(0, 0.0, 1.2, 0.0).is_greedy());

        let logits = [0.3f32, -1.7, 2.25, 0.0, 1.5, -0.25, 3.0, f32::NEG_INFINITY];
        for (t, p) in [(0.7f32, 1.0f32), (1.0, 0.9), (1.3, 0.5)] {
            let sp = SamplingParams { temperature: t, top_p: p, ..Default::default() };
            let history = sp.history(&[2, 6]);
            let new = sp.probs(&logits, 7, &history, &[4]);
            let old = logits_to_probs(&logits, 7, t, p);
            assert_eq!(new.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                old.iter().map(|v| v.to_bits()).collect::<Vec<_>>());
            let (mut a, mut b) = (Rng::from_seed(Some(9)), Rng::from_seed(Some(9)));
            for _ in 0..32 {
                assert_eq!(sp.sample(&logits, 7, &history, &mut a), sample_from_probs(&old, &mut b));
            }
        }
        // Default penalties: penalized argmax is the plain argmax.
        let h = TokenHistory::new(true, &[6]);
        assert_eq!(penalized_argmax(&logits, 7, &SamplingParams::default(), &h, &[6]), 6);
    }

    #[test]
    fn top_k_masks_all_but_the_k_largest() {
        let mut l = [1.0f32, 5.0, 3.0, 4.0, 2.0];
        apply_top_k(&mut l, 2);
        assert_eq!(l, [f32::NEG_INFINITY, 5.0, f32::NEG_INFINITY, 4.0, f32::NEG_INFINITY]);
        // Ties keep exactly k, earliest index first.
        let mut t = [2.0f32, 3.0, 2.0, 2.0];
        apply_top_k(&mut t, 2);
        assert_eq!(t, [2.0, 3.0, f32::NEG_INFINITY, f32::NEG_INFINITY]);
        let mut unchanged = [1.0f32, 2.0];
        apply_top_k(&mut unchanged, 0);
        apply_top_k(&mut unchanged, 9);
        assert_eq!(unchanged, [1.0, 2.0]);

        let sp = penalized(2, 0.0, 1.0, 1.0);
        let p = sp.probs(&[1.0, 5.0, 3.0, 4.0, 2.0], 5, &TokenHistory::default(), &[]);
        assert_eq!((p[0], p[2], p[4]), (0.0, 0.0, 0.0));
        assert!((p[1] + p[3] - 1.0).abs() < 1e-6 && p[1] > p[3]);
        // top_k applies before top_p: k = 3 then nucleus 0.5 keeps only the top token.
        let sp = SamplingParams { top_p: 0.5, ..penalized(3, 0.0, 1.0, 1.0) };
        assert_eq!(sp.probs(&[1.0, 5.0, 3.0, 4.0, 2.0], 5, &TokenHistory::default(), &[]), [0.0, 1.0, 0.0, 0.0, 0.0]);
    }

    #[test]
    fn repetition_penalty_divides_positive_and_multiplies_negative_logits() {
        let mut l = [2.0f32, -2.0, 4.0, -1.0, 0.5];
        let h = TokenHistory::new(true, &[0, 1, 0]); // prompt tokens count too
        apply_penalties(&mut l, &h, &[3, 3], 0.0, 2.0);
        assert_eq!(l, [1.0, -4.0, 4.0, -2.0, 0.5]);
        // Disabled histories are inert.
        let mut l = [2.0f32, -2.0];
        apply_penalties(&mut l, &TokenHistory::new(false, &[0, 1]), &[], 0.5, 2.0);
        assert_eq!(l, [2.0, -2.0]);
    }

    #[test]
    fn presence_penalty_applies_once_to_generated_tokens_only() {
        let mut l = [2.0f32, 2.0, 2.0, 2.0];
        let mut h = TokenHistory::new(true, &[0]); // prompt-only: no presence penalty
        h.push(1);
        h.push(1); // counted once
        apply_penalties(&mut l, &h, &[2, 2, 0], 0.5, 1.0);
        assert_eq!(l, [1.5, 1.5, 1.5, 2.0]);
        // Repetition then presence, each token once even when pending repeats history.
        let mut l = [2.0f32, 2.0, 2.0];
        apply_penalties(&mut l, &h, &[1, 2], 1.0, 2.0);
        assert_eq!(l, [1.0, 0.0, 0.0]);
        let mut l = [1.0f32, 1.0];
        apply_penalties(&mut l, &TokenHistory::new(true, &[]), &[1], -1.0, 1.0);
        assert_eq!(l, [1.0, 2.0]);
    }

    #[test]
    fn penalized_greedy_applies_penalties_before_argmax() {
        let logits = [1.0f32, 3.0, 2.5, -1.0];
        let mut h = TokenHistory::new(true, &[]);
        let presence = penalized(0, 1.0, 1.0, 0.0);
        assert_eq!(penalized_argmax(&logits, 4, &presence, &h, &[]), 1);
        h.push(1);
        assert_eq!(penalized_argmax(&logits, 4, &presence, &h, &[]), 2);
        assert_eq!(penalized_argmax(&logits, 4, &presence, &h, &[2]), 1);
        let rep = penalized(0, 0.0, 1.5, 0.0);
        assert_eq!(penalized_argmax(&logits, 4, &rep, &TokenHistory::new(true, &[1]), &[]), 2);
        // Temperature 0 with penalties: one-hot on the penalized argmax, so any proposal
        // verification (fixed, residual or direct) deterministically yields it.
        let p = presence.probs(&logits, 4, &h, &[]);
        assert_eq!(p, [0.0, 0.0, 1.0, 0.0]);
        let mut rng = Rng::from_seed(Some(3));
        for _ in 0..16 {
            assert_eq!(sample_from_probs(&p, &mut rng), 2);
            assert_eq!(sample_fixed_proposal(&p, 1, &mut rng), 2);
            assert_eq!(sample_fixed_proposal(&p, 2, &mut rng), 2);
            assert_eq!(sample_residual(&p, &[0.0, 1.0, 0.0, 0.0], &mut rng), 2);
        }
        // Only the first `unpadded_vocab` logits are eligible.
        assert_eq!(penalized_argmax(&[0.0, 1.0, 9.0], 2, &rep, &TokenHistory::default(), &[]), 1);
    }

    #[test]
    fn penalized_sampling_shifts_mass_away_from_repeats() {
        let logits = [2.0f32, 2.0];
        let sp = penalized(0, 0.0, 2.0, 1.0);
        let mut h = sp.history(&[]);
        h.push(0);
        let p = sp.probs(&logits, 2, &h, &[]);
        assert!((p[0] - 1.0 / (1.0 + 1f32.exp())).abs() < 1e-6, "{p:?}");
        assert!((p.iter().sum::<f32>() - 1.0).abs() < 1e-6);
    }

    #[test]
    fn residual_sampling_exact_target_distribution() {
        let p = [0.5f32, 0.25, 0.15, 0.10];
        let q = [0.2f32, 0.50, 0.20, 0.10];
        let mut counts = [0usize; 4];
        let mut rng = Rng::from_seed(Some(42));
        let trials = 100_000usize;
        for _ in 0..trials {
            let x = sample_from_probs(&q, &mut rng) as usize;
            let u = rng.next_f32();
            let chosen = if u * q[x] <= p[x] {
                x
            } else {
                sample_residual(&p, &q, &mut rng) as usize
            };
            counts[chosen] += 1;
        }
        for i in 0..4 {
            let emp = counts[i] as f32 / trials as f32;
            assert!(
                (emp - p[i]).abs() < 0.01,
                "bin {i}: expected {}, got {emp}",
                p[i]
            );
        }
    }

    fn bits(v: &[f32]) -> Vec<u32> {
        v.iter().map(|x| x.to_bits()).collect()
    }

    /// Logits with heavy ties, signed zeros and non-finite values to stress tie-breaking.
    fn tricky_logits(n: usize, seed: u64) -> Vec<f32> {
        let mut rng = Rng::from_seed(Some(seed));
        (0..n)
            .map(|i| match rng.next_u64() % 97 {
                0 => f32::NAN,
                1 => f32::NEG_INFINITY,
                2 if i % 5 == 0 => f32::INFINITY,
                3 => -0.0,
                4 => 0.0,
                r if r < 40 => (r % 7) as f32 * 0.5, // many exact ties
                _ => (rng.next_f32() - 0.5) * 12.0,
            })
            .collect()
    }

    fn proposal(rng: &mut Rng, n: usize, hot: &[u32]) -> SparseProposal {
        let mut q = SparseProposal::default();
        let mut raw = [0.0f32; SPARSE_PROPOSAL_CAP];
        let mut ids = [0u32; SPARSE_PROPOSAL_CAP];
        for j in 0..SPARSE_PROPOSAL_CAP {
            ids[j] = if j < hot.len() && j % 2 == 0 { hot[j] } else { (rng.next_u64() % n as u64) as u32 };
            raw[j] = if j % 5 == 4 { 0.0 } else { rng.next_f32() + 0.01 };
        }
        let sum: f32 = raw.iter().sum();
        for j in 0..SPARSE_PROPOSAL_CAP {
            q.push(ids[j], raw[j] / sum);
        }
        q
    }

    #[test]
    fn scratch_target_is_bit_identical_to_reference_probs_and_sampling() {
        let n = 3001;
        let logits = tricky_logits(n + 7, 11); // padded rows beyond `n` must be ignored
        let prompt: Vec<u32> = (0..400).map(|i| (i * 37 % n) as u32).collect();
        let mut scratch = SamplingScratch::default();
        let mut cases = 0;
        for &temperature in &[0.0f32, 0.7, 1.3] {
            for &top_p in &[1.0f32, 0.95, 0.5, 0.0] {
                for &top_k in &[0usize, 1, 5, 20, 256, 257, 5000] {
                    for &(presence, repetition) in &[(0.0f32, 1.0f32), (0.5, 1.0), (0.0, 1.3), (-0.3, 0.8)] {
                        let sp = SamplingParams { temperature, top_p, top_k, presence_penalty: presence, repetition_penalty: repetition, ..Default::default() };
                        let mut history = sp.history(&prompt);
                        history.extend(&[5, 17, 2999, 17]);
                        let pending = [17u32, 40, 41, 40];
                        let reference = sp.probs(&logits, n, &history, &pending);
                        let target = scratch.target_probs(&sp, &logits, n, &history, &pending);
                        assert_eq!(target.len(), reference.len());
                        let fast = target.to_dense();
                        assert_eq!(bits(&fast), bits(&reference), "t={temperature} p={top_p} k={top_k} pres={presence} rep={repetition}");
                        if temperature <= 0.0 || (1..=SPARSE_TOP_K_MAX).contains(&top_k) {
                            assert!(matches!(target, TargetProbs::Sparse { .. }));
                        }
                        for (tok, &pv) in reference.iter().enumerate() {
                            assert_eq!(target.prob(tok as u32).to_bits(), pv.to_bits());
                        }
                        // Identical draws for every sampling primitive, given the same stream.
                        let mut qrng = Rng::from_seed(Some(cases));
                        let hot: Vec<u32> = (0..n as u32).filter(|&t| reference[t as usize] > 0.0).take(8).collect();
                        for round in 0..12u64 {
                            let q = proposal(&mut qrng, n, &hot);
                            let qd = q.to_dense(n);
                            let cand = if round % 2 == 0 { hot.first().copied().unwrap_or(3) } else { (round * 131 % n as u64) as u32 };
                            let (mut a, mut b) = (Rng::from_seed(Some(round + 1)), Rng::from_seed(Some(round + 1)));
                            assert_eq!(target.sample(&mut a), sample_from_probs(&reference, &mut b));
                            assert_eq!(target.sample_residual(&q, &mut a), sample_residual(&reference, &qd, &mut b));
                            assert_eq!(sample_residual_sparse_q(&reference, &q, &mut a), sample_residual(&reference, &qd, &mut b));
                            assert_eq!(target.sample_fixed(cand, &mut a), sample_fixed_proposal(&reference, cand, &mut b));
                            let accepted_ref = {
                                let qc = qd[cand as usize];
                                if qc > 0.0 && b.next_f32() * qc < reference[cand as usize] { cand } else { sample_residual(&reference, &qd, &mut b) }
                            };
                            assert_eq!(target.verify(cand, &q, &mut a), accepted_ref);
                        }
                        cases += 1;
                    }
                }
            }
        }
        assert_eq!(cases, 3 * 4 * 7 * 4);
        // Reused scratch across vocabulary sizes leaves no stale state.
        let small = [1.0f32, 3.0, 3.0, 2.0];
        let sp = SamplingParams { temperature: 0.9, top_k: 2, ..Default::default() };
        let got = scratch.target_probs(&sp, &small, 4, &TokenHistory::default(), &[]).to_dense();
        assert_eq!(bits(&got), bits(&sp.probs(&small, 4, &TokenHistory::default(), &[])));
        assert!(got[1] > 0.0 && got[2] > 0.0 && got[0] == 0.0 && got[3] == 0.0);
    }

    #[test]
    fn sparse_top_k_keeps_lowest_ids_on_ties_and_handles_degenerate_rows() {
        let mut scratch = SamplingScratch::default();
        let none = TokenHistory::default();
        // Ties at the threshold: the lowest token ids win, like `apply_top_k`.
        let l = [2.0f32, 5.0, 2.0, 2.0, -0.0, 0.0, 5.0];
        for k in 1..=8 {
            let sp = SamplingParams { temperature: 1.0, top_k: k, ..Default::default() };
            let got = scratch.target_probs(&sp, &l, 7, &none, &[]).to_dense();
            assert_eq!(bits(&got), bits(&sp.probs(&l, 7, &none, &[])), "k={k}");
        }
        // No finite logit: the reference falls back to token 0.
        let dead = [f32::NAN, f32::NEG_INFINITY, f32::INFINITY];
        for k in [1usize, 2, 3] {
            let sp = SamplingParams { temperature: 0.8, top_k: k, top_p: 0.9, ..Default::default() };
            let got = scratch.target_probs(&sp, &dead, 3, &none, &[]).to_dense();
            assert_eq!(got, sp.probs(&dead, 3, &none, &[]));
            assert_eq!(got, [1.0, 0.0, 0.0]);
        }
        // Penalized greedy is a one-hot sparse row.
        let sp = penalized(20, 2.0, 1.0, 0.0);
        let mut h = sp.history(&[]);
        h.push(1);
        let t = scratch.target_probs(&sp, &[1.0, 3.0, 2.5], 3, &h, &[]);
        assert!(matches!(t, TargetProbs::Sparse { entries: [(2, 1.0)], n: 3 }));
    }

    #[test]
    fn sparse_proposal_merges_duplicates_and_drops_empty_mass() {
        let mut q = SparseProposal::default();
        assert!(q.is_empty());
        assert!(q.push(7, 0.25) && q.push(3, 0.0) && q.push(7, 0.25) && q.push(9, 0.5));
        assert!(q.push(1, f32::NAN));
        assert_eq!(q.len(), 2);
        assert_eq!((q.prob_of(7), q.prob_of(9), q.prob_of(3)), (0.5, 0.5, 0.0));
        assert_eq!(q.to_dense(10), [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.5, 0.0, 0.5]);
        for t in 0..14u32 {
            assert!(q.push(100 + t, 0.01));
        }
        assert!(!q.push(500, 0.01));
        assert_eq!(q.len(), SPARSE_PROPOSAL_CAP);
    }

    #[test]
    fn sparse_rejection_sampling_recovers_the_target_distribution() {
        // top_k = 4 sparse target vs a 16-way proposal that overlaps it only partly.
        let logits = [0.5f32, 2.0, -1.0, 1.5, 0.0, 3.0, -2.0, 1.0];
        let sp = SamplingParams { temperature: 0.8, top_k: 4, top_p: 0.97, ..Default::default() };
        let p = sp.probs(&logits, 8, &TokenHistory::default(), &[]);
        let mut q = SparseProposal::default();
        for (t, w) in [(0u32, 0.3f32), (1, 0.1), (2, 0.2), (5, 0.1), (6, 0.3)] {
            q.push(t, w);
        }
        let mut scratch = SamplingScratch::default();
        let target = scratch.target_probs(&sp, &logits, 8, &TokenHistory::default(), &[]);
        let mut rng = Rng::from_seed(Some(5));
        let mut counts = [0usize; 8];
        let trials = 200_000;
        for _ in 0..trials {
            let u = rng.next_f32();
            let mut cum = 0.0;
            let mut x = 6;
            for (t, w) in q.iter() {
                cum += w;
                if u < cum {
                    x = t;
                    break;
                }
            }
            counts[target.verify(x, &q, &mut rng) as usize] += 1;
        }
        for i in 0..8 {
            let emp = counts[i] as f32 / trials as f32;
            assert!((emp - p[i]).abs() < 0.006, "bin {i}: expected {}, got {emp}", p[i]);
        }
    }

    #[test]
    fn min_p_defaults_off_and_filters_relative_to_the_mode() {
        let d = SamplingParams::default();
        assert_eq!(d.min_p, 0.0);
        assert!(!d.has_logit_processing());
        let with_min_p = SamplingParams { temperature: 1.0, min_p: 0.05, ..Default::default() };
        assert!(with_min_p.has_logit_processing());
        assert!(!with_min_p.is_greedy());

        // Equal logits: every token survives any min_p <= 1, then renormalize.
        let mut flat = [0.25f32, 0.25, 0.25, 0.25];
        apply_min_p(&mut flat, 0.5);
        assert_eq!(flat, [0.25, 0.25, 0.25, 0.25]);
        apply_min_p(&mut flat, 0.0);
        assert_eq!(flat, [0.25, 0.25, 0.25, 0.25]);

        // max_p = 0.7, min_p = 0.2 keeps p >= 0.14.
        let mut p = [0.70f32, 0.20, 0.09, 0.01];
        apply_min_p(&mut p, 0.2);
        assert_eq!(p[2], 0.0);
        assert_eq!(p[3], 0.0);
        assert!((p[0] + p[1] - 1.0).abs() < 1e-6);
        assert!((p[0] - 0.70 / 0.90).abs() < 1e-6);
        assert!((p[1] - 0.20 / 0.90).abs() < 1e-6);

        // min_p >= 1 keeps only tokens tied at the mode.
        let mut peaked = [0.1f32, 0.8, 0.1];
        apply_min_p(&mut peaked, 1.0);
        assert_eq!(peaked, [0.0, 1.0, 0.0]);
    }

    #[test]
    fn min_p_applies_after_temperature_and_top_k_before_top_p() {
        let logits = [4.0f32, 3.0, 2.0, 0.0, -1.0];
        let history = TokenHistory::default();
        let base = logits_to_probs(&logits, 5, 1.0, 1.0);
        let max_p = base.iter().copied().fold(0.0f32, f32::max);
        let min_p = 0.15;
        let thresh = min_p * max_p;
        let mut expect = base.clone();
        apply_min_p(&mut expect, min_p);
        assert!(expect.iter().zip(base.iter()).any(|(&e, &b)| e == 0.0 && b < thresh && b > 0.0));

        let sp = SamplingParams { temperature: 1.0, min_p, ..Default::default() };
        let got = sp.probs(&logits, 5, &history, &[]);
        assert_eq!(bits(&got), bits(&expect));
        assert!(got.contains(&0.0), "min_p should drop the tail: {got:?}");
        assert!((got.iter().sum::<f32>() - 1.0).abs() < 1e-6);

        // top_k first: k=2 already drops the tail, then min_p on the survivors.
        let sp_k = SamplingParams { temperature: 1.0, top_k: 2, min_p: 0.5, ..Default::default() };
        let after_k = SamplingParams { temperature: 1.0, top_k: 2, ..Default::default() }
            .probs(&logits, 5, &history, &[]);
        let mut expect_k = after_k.clone();
        apply_min_p(&mut expect_k, 0.5);
        assert_eq!(bits(&sp_k.probs(&logits, 5, &history, &[])), bits(&expect_k));
        assert_eq!((expect_k[2], expect_k[3], expect_k[4]), (0.0, 0.0, 0.0));

        // min_p before top_p: a nucleus that would keep 3 tokens after min_p keeps fewer.
        let sp_p = SamplingParams { temperature: 1.0, min_p: 0.2, top_p: 0.8, ..Default::default() };
        let mut after_min = base.clone();
        apply_min_p(&mut after_min, 0.2);
        let got_p = sp_p.probs(&logits, 5, &history, &[]);
        assert!(got_p.iter().zip(after_min.iter()).all(|(&g, &m)| g == 0.0 || m > 0.0));
        assert!((got_p.iter().sum::<f32>() - 1.0).abs() < 1e-6);

        // Temperature zero stays one-hot on the argmax; min_p never moves greedy.
        let greedy = SamplingParams { temperature: 0.0, min_p: 0.5, ..Default::default() };
        assert_eq!(greedy.probs(&logits, 5, &history, &[]), [1.0, 0.0, 0.0, 0.0, 0.0]);

        // Scratch stays bit-identical, now via the sparse `min_p` path.
        let mut scratch = SamplingScratch::default();
        let target = scratch.target_probs(&sp_k, &logits, 5, &history, &[]);
        assert_eq!(bits(&target.to_dense()), bits(&sp_k.probs(&logits, 5, &history, &[])));
        assert!(matches!(target, TargetProbs::Sparse { .. }));
        let dense = scratch.target_probs(&sp, &logits, 5, &history, &[]);
        assert_eq!(bits(&dense.to_dense()), bits(&got));
        assert!(matches!(dense, TargetProbs::Sparse { .. }));
    }

    /// Sparse `min_p` must be bit-identical to the dense reference on every
    /// probability, and `sample` / `sample_fixed` / `verify` must draw the
    /// same token from the same RNG stream.
    fn assert_min_p_sparse_parity(
        params: &SamplingParams,
        logits: &[f32],
        n: usize,
        history: &TokenHistory,
        pending: &[u32],
    ) {
        let reference = params.probs(logits, n, history, pending);
        let mut scratch = SamplingScratch::default();
        let target = scratch.target_probs(params, logits, n, history, pending);
        assert!(
            matches!(target, TargetProbs::Sparse { .. }),
            "expected sparse min_p, got {target:?}"
        );
        assert_eq!(bits(&target.to_dense()), bits(&reference));
        if let TargetProbs::Sparse { entries, .. } = &target {
            assert!(entries.len() <= SPARSE_TOP_K_MAX, "entries: {}", entries.len());
            assert!(entries.windows(2).all(|w| w[0].0 < w[1].0), "entries not id-sorted: {entries:?}");
        }
        for (tok, &pv) in reference.iter().enumerate() {
            assert_eq!(target.prob(tok as u32).to_bits(), pv.to_bits(), "token {tok}");
        }
        let hot: Vec<u32> = (0..n as u32).filter(|&t| reference[t as usize] > 0.0).take(8).collect();
        let mut qrng = Rng::from_seed(Some(99));
        for round in 0..12u64 {
            let q = proposal(&mut qrng, n, &hot);
            let qd = q.to_dense(n);
            let cand = if round % 2 == 0 { hot.first().copied().unwrap_or(0) } else { (round * 131 % n as u64) as u32 };
            let (mut a, mut b) = (Rng::from_seed(Some(round + 1)), Rng::from_seed(Some(round + 1)));
            assert_eq!(target.sample(&mut a), sample_from_probs(&reference, &mut b), "sample round {round}");
            let (mut a, mut b) = (Rng::from_seed(Some(round + 1)), Rng::from_seed(Some(round + 1)));
            assert_eq!(target.sample_fixed(cand, &mut a), sample_fixed_proposal(&reference, cand, &mut b), "sample_fixed round {round}");
            let (mut a, mut b) = (Rng::from_seed(Some(round + 1)), Rng::from_seed(Some(round + 1)));
            let accepted_ref = {
                let qc = qd[cand as usize];
                if qc > 0.0 && b.next_f32() * qc < reference[cand as usize] {
                    cand
                } else {
                    sample_residual(&reference, &qd, &mut b)
                }
            };
            assert_eq!(target.verify(cand, &q, &mut a), accepted_ref, "verify round {round}");
        }
    }

    #[test]
    fn sparse_min_p_peaked_262144_matches_dense() {
        let mut logits = vec![-10.0f32; 262_144];
        for (i, &v) in [12.0f32, 11.0, 10.0, 9.0, 8.0, 7.0, 6.0, 5.0, 4.0, 3.0, 2.0, 1.0, 0.0].iter().enumerate() {
            logits[i] = v;
        }
        logits[100] = 8.5;
        logits[200] = 7.5;
        logits[262_143] = 9.5;
        let params = SamplingParams { temperature: 1.0, min_p: 0.005, ..Default::default() };
        assert_min_p_sparse_parity(&params, &logits, 262_144, &TokenHistory::default(), &[]);
        let mut scratch = SamplingScratch::default();
        let target = scratch.target_probs(&params, &logits, 262_144, &TokenHistory::default(), &[]);
        if let TargetProbs::Sparse { entries, .. } = &target {
            assert_eq!(entries.len(), 9, "entries: {entries:?}");
        } else {
            panic!("expected sparse");
        }
    }

    #[test]
    fn sparse_min_p_with_top_k_small_and_large() {
        let mut logits = vec![-10.0f32; 5000];
        for (i, &v) in [12.0f32, 11.0, 10.0, 9.0, 8.0, 7.0, 6.0, 5.0].iter().enumerate() {
            logits[i] = v;
        }
        logits[4000] = 9.5;
        let history = TokenHistory::default();
        // top_k <= SPARSE_TOP_K_MAX: heap selection path.
        assert_min_p_sparse_parity(
            &SamplingParams { temperature: 1.0, top_k: 8, min_p: 0.1, ..Default::default() },
            &logits, 5000, &history, &[],
        );
        assert_min_p_sparse_parity(
            &SamplingParams { temperature: 0.7, top_k: 256, min_p: 0.005, ..Default::default() },
            &logits, 5000, &history, &[],
        );
        // top_k > SPARSE_TOP_K_MAX: masked scan path, still few survivors.
        assert_min_p_sparse_parity(
            &SamplingParams { temperature: 1.0, top_k: 257, min_p: 0.005, ..Default::default() },
            &logits, 5000, &history, &[],
        );
        assert_min_p_sparse_parity(
            &SamplingParams { temperature: 1.0, top_k: 300, min_p: 0.005, ..Default::default() },
            &logits, 5000, &history, &[],
        );
    }

    #[test]
    fn sparse_min_p_with_top_p() {
        let mut logits = vec![-10.0f32; 1000];
        for (i, &v) in [12.0f32, 11.0, 10.0, 9.0, 8.0, 7.0, 6.0, 5.0, 4.0].iter().enumerate() {
            logits[i] = v;
        }
        let history = TokenHistory::default();
        for top_p in [0.9f32, 0.5, 0.0] {
            assert_min_p_sparse_parity(
                &SamplingParams { temperature: 1.0, min_p: 0.005, top_p, ..Default::default() },
                &logits, 1000, &history, &[],
            );
            assert_min_p_sparse_parity(
                &SamplingParams { temperature: 1.0, top_k: 300, min_p: 0.005, top_p, ..Default::default() },
                &logits, 1000, &history, &[],
            );
        }
    }

    #[test]
    fn sparse_min_p_with_penalties() {
        let mut logits = vec![-10.0f32; 1000];
        for (i, &v) in [12.0f32, 11.0, 10.0, 9.0, 8.0, 7.0, 6.0].iter().enumerate() {
            logits[i] = v;
        }
        let prompt: Vec<u32> = (0..50).map(|i| (i * 7 % 1000) as u32).collect();
        let params = SamplingParams {
            temperature: 1.0,
            min_p: 0.005,
            presence_penalty: 0.5,
            repetition_penalty: 1.3,
            ..Default::default()
        };
        let history = params.history(&prompt);
        assert_min_p_sparse_parity(&params, &logits, 1000, &history, &[3, 17, 17]);
        let params2 = SamplingParams {
            temperature: 0.8,
            top_k: 300,
            min_p: 0.01,
            presence_penalty: -0.3,
            repetition_penalty: 0.8,
            ..Default::default()
        };
        let history2 = params2.history(&prompt);
        assert_min_p_sparse_parity(&params2, &logits, 1000, &history2, &[1, 2]);
    }

    #[test]
    fn sparse_min_p_uniform_falls_back_to_dense() {
        let logits = vec![0.0f32; 1000];
        let params = SamplingParams { temperature: 1.0, min_p: 0.005, ..Default::default() };
        let mut scratch = SamplingScratch::default();
        let target = scratch.target_probs(&params, &logits, 1000, &TokenHistory::default(), &[]);
        assert!(matches!(target, TargetProbs::Dense(_)), "uniform should fall back: {target:?}");
        assert_eq!(bits(&target.to_dense()), bits(&params.probs(&logits, 1000, &TokenHistory::default(), &[])));
        // Same fallback through the masked top_k > SPARSE_TOP_K_MAX path.
        let params_k = SamplingParams { temperature: 1.0, top_k: 300, min_p: 0.005, ..Default::default() };
        let target_k = scratch.target_probs(&params_k, &logits, 1000, &TokenHistory::default(), &[]);
        assert!(matches!(target_k, TargetProbs::Dense(_)));
        assert_eq!(bits(&target_k.to_dense()), bits(&params_k.probs(&logits, 1000, &TokenHistory::default(), &[])));
    }

    #[test]
    fn sparse_min_p_edge_cases() {
        let history = TokenHistory::default();
        // NaN and -inf carry no mass.
        let logits = [f32::NAN, 5.0, f32::NEG_INFINITY, 4.0, 3.0, f32::NEG_INFINITY, f32::NAN];
        assert_min_p_sparse_parity(
            &SamplingParams { temperature: 1.0, min_p: 0.1, ..Default::default() },
            &logits, 7, &history, &[],
        );
        // All -inf / all NaN: dense returns probs[0] = 1.
        for logits in [[f32::NEG_INFINITY; 5], [f32::NAN; 5]] {
            let params = SamplingParams { temperature: 1.0, min_p: 0.005, ..Default::default() };
            let mut scratch = SamplingScratch::default();
            let target = scratch.target_probs(&params, &logits, 5, &history, &[]);
            assert_eq!(bits(&target.to_dense()), bits(&params.probs(&logits, 5, &history, &[])));
            assert!(matches!(target, TargetProbs::Sparse { .. }));
        }
        // Exact threshold boundary: exp(-ln 2) is exactly 0.5 in FP32, so
        // with logits [0, -ln 2] the second probability is exactly half the
        // first. min_p = 0.5 keeps it (drop is strict `p < thresh`); the
        // next float up drops it.
        let logits = [0.0f32, -std::f32::consts::LN_2, -10.0];
        let base = SamplingParams { temperature: 1.0, ..Default::default() }.probs(&logits, 3, &history, &[]);
        assert_eq!(base[1].to_bits(), (base[0] * 0.5).to_bits(), "boundary setup: {base:?}");
        assert_min_p_sparse_parity(
            &SamplingParams { temperature: 1.0, min_p: 0.5, ..Default::default() },
            &logits, 3, &history, &[],
        );
        assert_min_p_sparse_parity(
            &SamplingParams { temperature: 1.0, min_p: 0.5f32.next_up(), ..Default::default() },
            &logits, 3, &history, &[],
        );
        assert_min_p_sparse_parity(
            &SamplingParams { temperature: 1.0, top_k: 2, min_p: 0.5, ..Default::default() },
            &logits, 3, &history, &[],
        );
        // min_p > 1 drops everything: all-zero with top_p >= 1, one-hot
        // token 0 with top_p < 1, matching the dense path.
        let logits = [4.0f32, 3.0, 2.0];
        assert_min_p_sparse_parity(
            &SamplingParams { temperature: 1.0, min_p: 2.0, ..Default::default() },
            &logits, 3, &history, &[],
        );
        assert_min_p_sparse_parity(
            &SamplingParams { temperature: 1.0, min_p: 2.0, top_p: 0.9, ..Default::default() },
            &logits, 3, &history, &[],
        );
        // Temperature zero is untouched by min_p.
        let mut scratch = SamplingScratch::default();
        let target = scratch.target_probs(
            &SamplingParams { temperature: 0.0, min_p: 0.5, ..Default::default() },
            &logits, 3, &history, &[],
        );
        assert_eq!(target.to_dense(), [1.0, 0.0, 0.0]);
    }

    #[test]
    fn draft_temp_scale_env_parsing() {
        assert_eq!(parse_draft_temp_scale("0.85").unwrap(), 0.85);
        assert_eq!(parse_draft_temp_scale(" 1.0 ").unwrap(), 1.0);
        assert_eq!(parse_draft_temp_scale("2.0").unwrap(), 2.0);
        assert_eq!(parse_draft_temp_scale("2").unwrap(), 2.0);
        assert!(parse_draft_temp_scale("0.0001").unwrap() > 0.0);
        for bad in ["0.0", "0", "-0.1", "-1", "2.01", "2.1", "NaN", "nan", "inf", "Inf", "+inf", "-inf", "", "abc", "1.0x"] {
            let err = parse_draft_temp_scale(bad).unwrap_err();
            assert!(err.contains(DRAFT_TEMP_SCALE_ENV), "missing env name in {err}");
            assert!(err.contains("finite number"), "unclear error for {bad:?}: {err}");
        }

        let _lock = draft_temp_scale_test_lock();
        {
            let _env = DraftTempScaleEnvGuard::set(None);
            assert_eq!(validate_draft_temp_scale_env().unwrap(), None);
        }
        {
            let _env = DraftTempScaleEnvGuard::set(Some(""));
            assert_eq!(validate_draft_temp_scale_env().unwrap(), None);
        }
        {
            let _env = DraftTempScaleEnvGuard::set(Some("   "));
            assert_eq!(validate_draft_temp_scale_env().unwrap(), None);
        }
        {
            let _env = DraftTempScaleEnvGuard::set(Some("0.85"));
            assert_eq!(validate_draft_temp_scale_env().unwrap(), Some(0.85));
        }
        {
            let _env = DraftTempScaleEnvGuard::set(Some("2.0"));
            assert_eq!(validate_draft_temp_scale_env().unwrap(), Some(2.0));
        }
        for bad in ["0.0", "-1", "2.01", "NaN", "inf"] {
            let _env = DraftTempScaleEnvGuard::set(Some(bad));
            assert!(validate_draft_temp_scale_env().is_err(), "expected error for {bad}");
        }
    }

    #[test]
    fn draft_proposal_temperature_seeded_unseeded_and_greedy() {
        let _lock = draft_temp_scale_test_lock();
        let _env = DraftTempScaleEnvGuard::set(None);

        assert_eq!(configured_draft_temp_scale(false), DEFAULT_DRAFT_TEMP_SCALE);
        assert_eq!(configured_draft_temp_scale(true), 1.0);

        let unseeded = SamplingParams { temperature: 1.0, seed: None, ..Default::default() };
        assert!((unseeded.draft_proposal_temperature() - 0.85).abs() < 1e-6);
        let cooled = unseeded.draft_proposal_params();
        assert!((cooled.temperature - 0.85).abs() < 1e-6);
        assert_eq!(cooled.top_p, unseeded.top_p);
        assert_eq!(cooled.top_k, unseeded.top_k);
        assert_eq!(cooled.min_p, unseeded.min_p);
        assert_eq!(cooled.presence_penalty, unseeded.presence_penalty);
        assert_eq!(cooled.repetition_penalty, unseeded.repetition_penalty);
        assert_eq!(cooled.seed, unseeded.seed);
        assert_eq!(cooled.stop, unseeded.stop);

        let seeded = SamplingParams { temperature: 1.0, seed: Some(42), top_p: 0.9, top_k: 20, min_p: 0.05, presence_penalty: 0.5, repetition_penalty: 1.05, stop: vec!["END".into()] };
        assert_eq!(seeded.draft_proposal_temperature(), 1.0);
        let seeded_draft = seeded.draft_proposal_params();
        assert_eq!(seeded_draft.temperature, 1.0);
        assert_eq!(seeded_draft.top_p, 0.9);
        assert_eq!(seeded_draft.top_k, 20);
        assert_eq!(seeded_draft.min_p, 0.05);
        assert_eq!(seeded_draft.presence_penalty, 0.5);
        assert_eq!(seeded_draft.repetition_penalty, 1.05);
        assert_eq!(seeded_draft.seed, Some(42));
        assert_eq!(seeded_draft.stop, vec!["END".to_string()]);

        let greedy = SamplingParams { temperature: 0.0, seed: None, ..Default::default() };
        assert_eq!(greedy.draft_proposal_temperature(), 0.0);
        assert_eq!(greedy.draft_proposal_params().temperature, 0.0);
        let greedy_seeded = SamplingParams { temperature: 0.0, seed: Some(42), ..Default::default() };
        assert_eq!(greedy_seeded.draft_proposal_temperature(), 0.0);

        let tiny = SamplingParams { temperature: 1e-6, seed: None, ..Default::default() };
        assert_eq!(tiny.draft_proposal_temperature(), 1e-5);

        let nan = SamplingParams { temperature: f32::NAN, seed: None, ..Default::default() };
        assert!(nan.draft_proposal_temperature().is_nan());
        let inf = SamplingParams { temperature: f32::INFINITY, seed: None, ..Default::default() };
        assert_eq!(inf.draft_proposal_temperature(), f32::INFINITY);

        let _override = DraftTempScaleEnvGuard::set(Some("0.60"));
        assert_eq!(configured_draft_temp_scale(false), 0.60);
        assert_eq!(configured_draft_temp_scale(true), 0.60);
        assert!((unseeded.draft_proposal_temperature() - 0.60).abs() < 1e-6);
        assert!((seeded.draft_proposal_temperature() - 0.60).abs() < 1e-6);
        assert_eq!(greedy.draft_proposal_temperature(), 0.0);
    }

    #[test]
    fn cooled_draft_rejection_sampling_matches_target_distribution() {
        let _lock = draft_temp_scale_test_lock();
        assert_cooled_draft_rejection_exactness("sampling");
    }
}
