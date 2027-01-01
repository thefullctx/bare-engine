//! Deterministic multi-lane continuous batching scheduler for NemoChonk serving.
//!
//! This module is intentionally self-contained: it compiles both as a `#[path]`
//! integration-test module and when later wired into `bare-model`. It performs
//! no I/O and does not touch the GPU.

/// Serving lane index in `0..max_lanes`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct LaneId(pub usize);

/// Occupancy of one continuous-batching lane.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LaneState {
    Empty,
    Prefilling { done: usize, total: usize },
    Decoding,
    Finished,
    Cancelled,
}

/// Admission and interleaving limits for `1..=4` weight-shared lanes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BatchPolicy {
    pub max_lanes: usize,
    pub prefill_chunk_tokens: usize,
    pub decode_priority_steps: usize,
}

/// Solo prefill chunk (tokens) when a single lane prefills alone in exact mode.
pub const SOLO_PREFILL_CHUNK_EXACT: usize = 2048;

/// Solo prefill chunk (tokens) when a single lane prefills alone in fast mode.
pub const SOLO_PREFILL_CHUNK_FAST: usize = 4096;

/// Solo prefill chunk for `fast` mode: [`SOLO_PREFILL_CHUNK_FAST`] when `fast`,
/// otherwise [`SOLO_PREFILL_CHUNK_EXACT`].
///
/// Callers that know the execution mode pass `mode == ExecMode::Fast` here.
/// Taking a plain `bool` keeps this module self-contained: it compiles both
/// as a `#[path]` integration-test module and as part of `bare-model`, with
/// no `crate::exec_mode` import.
pub fn solo_prefill_chunk_for_fast(fast: bool) -> usize {
    if fast {
        SOLO_PREFILL_CHUNK_FAST
    } else {
        SOLO_PREFILL_CHUNK_EXACT
    }
}

/// One scheduler decision for the serving loop.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum BatchStep {
    Idle,
    SingleLaneSpeculative {
        lane: LaneId,
    },
    PrefillChunk {
        lane: LaneId,
        start: usize,
        len: usize,
    },
    BatchedDecode {
        lanes: Vec<LaneId>,
    },
}

/// Output of one single-lane speculative round (tokens predicted after `anchor`, plus counters).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct LaneSpecStep {
    pub tokens: Vec<u32>,
    pub drafted: u64,
    pub accepted: u64,
    pub rounds: u64,
}

/// Fixed NemoChonk per-lane recurrent and KV geometry.
#[derive(Clone, Copy, Debug)]
pub struct LaneGeometry {
    pub gdp_layers: usize,
    pub n_heads: usize,
    pub v_dim: usize,
    pub k_dim: usize,
    pub conv_dim: usize,
    pub conv_width: usize,
    pub kv_bytes_per_token: usize,
}

impl LaneGeometry {
    /// Published NemoChonk-95B constants used for multi-lane state sizing.
    ///
    /// GDP recurrent state is FP32 `[layers, heads, v_dim, k_dim]`:
    /// `32 * 24 * 64 * 128 * 4 = 25_165_824` bytes (~25.17 MB) per lane.
    /// Conv state is BF16 over `gdp_conv_channels = 18_432` with `conv_width = 3`:
    /// `32 * 18_432 * 3 * 2 = 3_538_944` bytes (~3.5 MiB) per lane.
    /// Target DSA KV+indexer traffic is `5280` B/tok.
    pub fn nemochonk_95b_default() -> Self {
        Self {
            gdp_layers: 32,
            n_heads: 24,
            v_dim: 64,
            k_dim: 128,
            conv_dim: 18_432,
            conv_width: 3,
            kv_bytes_per_token: 5_280,
        }
    }
}

fn checked_mul_u64(a: u64, b: u64, what: &str) -> Result<u64, String> {
    a.checked_mul(b)
        .ok_or_else(|| format!("{what} overflow: {a} * {b}"))
}

fn checked_add_u64(a: u64, b: u64, what: &str) -> Result<u64, String> {
    a.checked_add(b)
        .ok_or_else(|| format!("{what} overflow: {a} + {b}"))
}

fn usize_to_u64(value: usize, what: &str) -> Result<u64, String> {
    u64::try_from(value).map_err(|_| format!("{what} does not fit in u64"))
}

/// `(gdp_state_bytes + conv_state_bytes + kv_bytes) * lanes` with checked arithmetic.
pub fn estimate_multilane_state_bytes(
    geom: LaneGeometry,
    lanes: usize,
    planned_kv_tokens_per_lane: usize,
) -> Result<u64, String> {
    if lanes == 0 {
        return Err("lanes must be >= 1".into());
    }
    let layers = usize_to_u64(geom.gdp_layers, "gdp_layers")?;
    let heads = usize_to_u64(geom.n_heads, "n_heads")?;
    let v_dim = usize_to_u64(geom.v_dim, "v_dim")?;
    let k_dim = usize_to_u64(geom.k_dim, "k_dim")?;
    let conv_dim = usize_to_u64(geom.conv_dim, "conv_dim")?;
    let conv_width = usize_to_u64(geom.conv_width, "conv_width")?;
    let kv_bpt = usize_to_u64(geom.kv_bytes_per_token, "kv_bytes_per_token")?;
    let tokens = usize_to_u64(planned_kv_tokens_per_lane, "planned_kv_tokens_per_lane")?;
    let lane_count = usize_to_u64(lanes, "lanes")?;

    let gdp_state_bytes = checked_mul_u64(
        checked_mul_u64(
            checked_mul_u64(
                checked_mul_u64(layers, heads, "GDP heads")?,
                v_dim,
                "GDP v_dim",
            )?,
            k_dim,
            "GDP k_dim",
        )?,
        4,
        "GDP FP32 state",
    )?;
    let conv_state_bytes = checked_mul_u64(
        checked_mul_u64(
            checked_mul_u64(layers, conv_dim, "conv dim")?,
            conv_width,
            "conv width",
        )?,
        2,
        "conv BF16 state",
    )?;
    let kv_bytes = checked_mul_u64(tokens, kv_bpt, "KV bytes")?;
    let per_lane = checked_add_u64(
        checked_add_u64(gdp_state_bytes, conv_state_bytes, "GDP+conv state")?,
        kv_bytes,
        "per-lane state",
    )?;
    checked_mul_u64(per_lane, lane_count, "multi-lane state")
}

fn common_prefix_len(cached: &[u32], prompt: &[u32]) -> usize {
    cached
        .iter()
        .zip(prompt.iter())
        .take_while(|(a, b)| a == b)
        .count()
}

#[derive(Clone, Debug)]
struct Lane {
    state: LaneState,
    cache: Vec<u32>,
    prompt: Vec<u32>,
    generated: usize,
    max_new_tokens: usize,
}

impl Lane {
    fn empty() -> Self {
        Self {
            state: LaneState::Empty,
            cache: Vec::new(),
            prompt: Vec::new(),
            generated: 0,
            max_new_tokens: 0,
        }
    }

    fn occupied(&self) -> bool {
        !matches!(self.state, LaneState::Empty)
    }
}

/// Pure-Rust continuous batching scheduler. No I/O, no GPU, no interior mutability.
#[derive(Debug)]
pub struct NemoChonkBatchScheduler {
    policy: BatchPolicy,
    lanes: Vec<Lane>,
    consecutive_decode_steps: usize,
    next_prefill_cursor: usize,
    solo_prefill_chunk_tokens: usize,
}

impl NemoChonkBatchScheduler {
    pub fn new(policy: BatchPolicy) -> Result<Self, String> {
        if !(1..=4).contains(&policy.max_lanes) {
            return Err(format!(
                "max_lanes must be in 1..=4, got {}",
                policy.max_lanes
            ));
        }
        if policy.prefill_chunk_tokens == 0 {
            return Err("prefill_chunk_tokens must be > 0".into());
        }
        Ok(Self {
            lanes: vec![Lane::empty(); policy.max_lanes],
            solo_prefill_chunk_tokens: policy.prefill_chunk_tokens,
            policy,
            consecutive_decode_steps: 0,
            next_prefill_cursor: 0,
        })
    }

    /// Raise the prefill chunk size used when a single lane is prefilling alone.
    ///
    /// `tokens` must be `> 0` and `>= policy.prefill_chunk_tokens`. Existing
    /// schedulers keep `solo_prefill_chunk_tokens == policy.prefill_chunk_tokens`
    /// until this builder is applied.
    pub fn with_solo_prefill_chunk(mut self, tokens: usize) -> Result<Self, String> {
        if tokens == 0 {
            return Err("solo_prefill_chunk_tokens must be > 0".into());
        }
        if tokens < self.policy.prefill_chunk_tokens {
            return Err(format!(
                "solo_prefill_chunk_tokens {tokens} must be >= prefill_chunk_tokens {}",
                self.policy.prefill_chunk_tokens
            ));
        }
        self.solo_prefill_chunk_tokens = tokens;
        Ok(self)
    }

    pub fn solo_prefill_chunk_tokens(&self) -> usize {
        self.solo_prefill_chunk_tokens
    }

    /// Set the solo prefill chunk from the execution mode.
    ///
    /// `fast` selects [`SOLO_PREFILL_CHUNK_FAST`] (4096); otherwise
    /// [`SOLO_PREFILL_CHUNK_EXACT`] (2048) is used. Callers that know the
    /// execution mode pass `mode == ExecMode::Fast`. Delegates to
    /// [`Self::with_solo_prefill_chunk`], so a mode chunk below
    /// `policy.prefill_chunk_tokens` is rejected the same way.
    pub fn with_fast_solo_prefill_chunk(self, fast: bool) -> Result<Self, String> {
        self.with_solo_prefill_chunk(solo_prefill_chunk_for_fast(fast))
    }

    pub fn submit(
        &mut self,
        request_id: u64,
        prompt_tokens: Vec<u32>,
        max_new_tokens: usize,
    ) -> Result<(LaneId, usize), String> {
        let _ = request_id;
        if prompt_tokens.is_empty() {
            return Err("prompt_tokens must be non-empty".into());
        }
        if max_new_tokens == 0 {
            return Err("max_new_tokens must be > 0".into());
        }
        let Some((lane_id, prefix_len)) = self.best_lane_for_prefix(&prompt_tokens) else {
            return Err(format!(
                "all {} lanes are busy/occupied; reject until a lane is released",
                self.policy.max_lanes
            ));
        };
        let lane = &mut self.lanes[lane_id.0];
        lane.cache.truncate(prefix_len);
        lane.prompt = prompt_tokens;
        lane.generated = 0;
        lane.max_new_tokens = max_new_tokens;
        let total = lane.prompt.len();
        if prefix_len == total {
            lane.state = LaneState::Decoding;
        } else {
            lane.state = LaneState::Prefilling {
                done: prefix_len,
                total,
            };
        }
        Ok((lane_id, prefix_len))
    }

    /// [`Self::submit`] onto `lane_id`, which must be empty, whatever the other lanes hold.
    /// Returns how much of the prompt the lane's cache already has.
    pub fn submit_on_lane(
        &mut self,
        lane_id: LaneId,
        request_id: u64,
        prompt_tokens: Vec<u32>,
        max_new_tokens: usize,
    ) -> Result<usize, String> {
        let _ = request_id;
        if prompt_tokens.is_empty() {
            return Err("prompt_tokens must be non-empty".into());
        }
        if max_new_tokens == 0 {
            return Err("max_new_tokens must be > 0".into());
        }
        let lane = self.lane_mut(lane_id)?;
        if lane.state != LaneState::Empty {
            return Err(format!(
                "lane {} is busy/occupied ({:?}); reject until it is released",
                lane_id.0, lane.state
            ));
        }
        let prefix_len = common_prefix_len(&lane.cache, &prompt_tokens);
        let total = prompt_tokens.len();
        lane.cache.truncate(prefix_len);
        lane.prompt = prompt_tokens;
        lane.generated = 0;
        lane.max_new_tokens = max_new_tokens;
        lane.state = if prefix_len == total {
            LaneState::Decoding
        } else {
            LaneState::Prefilling {
                done: prefix_len,
                total,
            }
        };
        Ok(prefix_len)
    }

    pub fn best_lane_for_prefix(&self, prompt: &[u32]) -> Option<(LaneId, usize)> {
        let mut best: Option<(LaneId, usize)> = None;
        for (idx, lane) in self.lanes.iter().enumerate() {
            if lane.state != LaneState::Empty {
                continue;
            }
            let prefix_len = common_prefix_len(&lane.cache, prompt);
            let candidate = (LaneId(idx), prefix_len);
            best = Some(match best {
                None => candidate,
                Some((_, best_len)) if prefix_len > best_len => candidate,
                Some(current) => current,
            });
        }
        best
    }

    /// Synchronizes an empty lane's cached tokens with the runtime's exact resident prefix.
    pub fn sync_lane_cache(&mut self, lane: LaneId, tokens: Vec<u32>) -> Result<(), String> {
        let slot = self.lane_mut(lane)?;
        if slot.state != LaneState::Empty {
            return Err(format!(
                "lane {} cannot sync cache while {:?}",
                lane.0, slot.state
            ));
        }
        slot.cache = tokens;
        Ok(())
    }

    pub fn next_step(&mut self) -> BatchStep {
        let decoding = self.decoding_lanes();
        let prefilling = self.prefilling_lanes();
        if decoding.is_empty() && prefilling.is_empty() {
            self.consecutive_decode_steps = 0;
            return BatchStep::Idle;
        }

        let admit_prefill = !prefilling.is_empty()
            && (decoding.is_empty()
                || self.consecutive_decode_steps >= self.policy.decode_priority_steps);
        if admit_prefill {
            let lane = self.pick_prefill_lane(&prefilling);
            let solo = decoding.is_empty() && prefilling.len() == 1;
            self.consecutive_decode_steps = 0;
            self.next_prefill_cursor = lane.0.saturating_add(1);
            return self.prefill_chunk_for(lane, solo);
        }

        self.consecutive_decode_steps = self.consecutive_decode_steps.saturating_add(1);
        if decoding.len() == 1 {
            BatchStep::SingleLaneSpeculative { lane: decoding[0] }
        } else {
            BatchStep::BatchedDecode { lanes: decoding }
        }
    }

    pub fn complete_prefill_chunk(
        &mut self,
        lane: LaneId,
        tokens_done: usize,
    ) -> Result<(), String> {
        let chunk = self
            .policy
            .prefill_chunk_tokens
            .max(self.solo_prefill_chunk_tokens);
        let slot = self.lane_mut(lane)?;
        match slot.state {
            LaneState::Prefilling { done, total } => {
                if tokens_done == 0 {
                    return Err(format!("lane {} prefill chunk length must be > 0", lane.0));
                }
                let remaining = total.saturating_sub(done);
                if tokens_done > remaining {
                    return Err(format!(
                        "lane {} prefill tokens_done {tokens_done} exceeds remaining {remaining}",
                        lane.0
                    ));
                }
                if tokens_done > chunk && tokens_done != remaining {
                    return Err(format!(
                        "lane {} prefill tokens_done {tokens_done} exceeds chunk size {chunk}",
                        lane.0
                    ));
                }
                let new_done = done + tokens_done;
                slot.cache.extend_from_slice(&slot.prompt[done..new_done]);
                if new_done == total {
                    slot.state = LaneState::Decoding;
                } else {
                    slot.state = LaneState::Prefilling {
                        done: new_done,
                        total,
                    };
                }
                Ok(())
            }
            other => Err(format!(
                "lane {} cannot complete a prefill chunk from {other:?}",
                lane.0
            )),
        }
    }

    pub fn record_decode_token(
        &mut self,
        lane: LaneId,
        token: u32,
        is_eos: bool,
    ) -> Result<(), String> {
        let slot = self.lane_mut(lane)?;
        if slot.state != LaneState::Decoding {
            return Err(format!(
                "lane {} cannot record a decode token from {:?}",
                lane.0, slot.state
            ));
        }
        slot.cache.push(token);
        slot.generated = slot.generated.saturating_add(1);
        if is_eos || slot.generated >= slot.max_new_tokens {
            slot.state = LaneState::Finished;
        }
        Ok(())
    }

    pub fn cancel(&mut self, lane: LaneId) -> Result<(), String> {
        let slot = self.lane_mut(lane)?;
        match slot.state {
            LaneState::Prefilling { done, .. } => {
                slot.cache.truncate(done);
                slot.prompt.clear();
                slot.generated = 0;
                slot.max_new_tokens = 0;
                slot.state = LaneState::Cancelled;
                Ok(())
            }
            LaneState::Decoding => {
                slot.prompt.clear();
                slot.max_new_tokens = 0;
                slot.state = LaneState::Cancelled;
                Ok(())
            }
            other => Err(format!("lane {} cannot cancel from {other:?}", lane.0)),
        }
    }

    pub fn release_lane(&mut self, lane: LaneId) -> Result<(), String> {
        let slot = self.lane_mut(lane)?;
        match slot.state {
            LaneState::Finished | LaneState::Cancelled => {
                slot.prompt.clear();
                slot.generated = 0;
                slot.max_new_tokens = 0;
                slot.state = LaneState::Empty;
                Ok(())
            }
            other => Err(format!("lane {} cannot release from {other:?}", lane.0)),
        }
    }

    pub fn lane_state(&self, lane: LaneId) -> Option<LaneState> {
        self.lanes.get(lane.0).map(|slot| slot.state)
    }

    pub fn active_lanes(&self) -> usize {
        self.lanes.iter().filter(|lane| lane.occupied()).count()
    }

    fn lane_mut(&mut self, lane: LaneId) -> Result<&mut Lane, String> {
        self.lanes
            .get_mut(lane.0)
            .ok_or_else(|| format!("invalid lane id {}", lane.0))
    }

    fn decoding_lanes(&self) -> Vec<LaneId> {
        self.lanes
            .iter()
            .enumerate()
            .filter(|(_, lane)| lane.state == LaneState::Decoding)
            .map(|(idx, _)| LaneId(idx))
            .collect()
    }

    fn prefilling_lanes(&self) -> Vec<LaneId> {
        self.lanes
            .iter()
            .enumerate()
            .filter(|(_, lane)| matches!(lane.state, LaneState::Prefilling { .. }))
            .map(|(idx, _)| LaneId(idx))
            .collect()
    }

    fn pick_prefill_lane(&self, prefilling: &[LaneId]) -> LaneId {
        prefilling
            .iter()
            .copied()
            .find(|lane| lane.0 >= self.next_prefill_cursor)
            .unwrap_or(prefilling[0])
    }

    fn prefill_chunk_for(&self, lane: LaneId, solo: bool) -> BatchStep {
        match self.lanes[lane.0].state {
            LaneState::Prefilling { done, total } => {
                let remaining = total.saturating_sub(done);
                let chunk = if solo {
                    self.solo_prefill_chunk_tokens
                } else {
                    self.policy.prefill_chunk_tokens
                };
                let len = remaining.min(chunk);
                BatchStep::PrefillChunk {
                    lane,
                    start: done,
                    len,
                }
            }
            _ => BatchStep::Idle,
        }
    }
}
