use std::fmt;
use std::fs;
use std::io;

pub const GIB: u64 = 1024 * 1024 * 1024;
pub const MIB: u64 = 1024 * 1024;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MemoryProfile {
    Spark64GB,
    Spark128GB,
}

impl fmt::Display for MemoryProfile {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            MemoryProfile::Spark64GB => write!(f, "Spark-64GB"),
            MemoryProfile::Spark128GB => write!(f, "Spark-128GB"),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HostMemInfo {
    pub mem_total_bytes: u64,
    pub mem_available_bytes: u64,
    pub swap_total_bytes: u64,
    pub swap_free_bytes: u64,
}

impl HostMemInfo {
    pub fn read_proc_meminfo() -> io::Result<Self> {
        let contents = fs::read_to_string("/proc/meminfo")?;
        Self::parse(&contents)
    }

    pub fn parse(contents: &str) -> io::Result<Self> {
        let mut mem_total = None;
        let mut mem_available = None;
        let mut swap_total = 0u64;
        let mut swap_free = 0u64;

        for line in contents.lines() {
            let mut parts = line.split_whitespace();
            let Some(key) = parts.next() else { continue };
            let Some(val_str) = parts.next() else {
                continue;
            };
            let Ok(kb) = val_str.parse::<u64>() else {
                continue;
            };
            let bytes = kb.saturating_mul(1024);
            match key {
                "MemTotal:" => mem_total = Some(bytes),
                "MemAvailable:" => mem_available = Some(bytes),
                "SwapTotal:" => swap_total = bytes,
                "SwapFree:" => swap_free = bytes,
                _ => {}
            }
        }

        let mem_total_bytes = mem_total.ok_or_else(|| {
            io::Error::new(io::ErrorKind::InvalidData, "MemTotal missing in /proc/meminfo")
        })?;
        let mem_available_bytes = mem_available.ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::InvalidData,
                "MemAvailable missing in /proc/meminfo",
            )
        })?;

        Ok(Self {
            mem_total_bytes,
            mem_available_bytes,
            swap_total_bytes: swap_total,
            swap_free_bytes: swap_free,
        })
    }
}

#[derive(Debug, Clone, Default)]
pub struct MemoryGuardConfig {
    pub max_mem_bytes: Option<u64>,
    pub os_reserve_bytes: Option<u64>,
}

#[derive(Debug, Clone)]
pub struct MemoryBudget {
    pub profile: MemoryProfile,
    pub effective_total_bytes: u64,
    pub os_reserve_bytes: u64,
    pub current_available_bytes: u64,
    pub hard_ceiling_bytes: u64,
    pub weights_bytes: u64,
    pub kv_arena_bytes: u64,
    pub warnings: Vec<String>,
}

#[derive(Debug, Clone)]
pub enum MemoryGuardError {
    Io(String),
    WeightsExceedCeiling {
        weights_bytes: u64,
        hard_ceiling_bytes: u64,
    },
    InsufficientHeadroom {
        requested_bytes: u64,
        available_bytes: u64,
        os_reserve_bytes: u64,
    },
}

impl fmt::Display for MemoryGuardError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            MemoryGuardError::Io(msg) => write!(f, "memory guard I/O error: {msg}"),
            MemoryGuardError::WeightsExceedCeiling {
                weights_bytes,
                hard_ceiling_bytes,
            } => write!(
                f,
                "weights ({:.2} GiB) exceed Anti-Zombie hard ceiling ({:.2} GiB)",
                *weights_bytes as f64 / GIB as f64,
                *hard_ceiling_bytes as f64 / GIB as f64
            ),
            MemoryGuardError::InsufficientHeadroom {
                requested_bytes,
                available_bytes,
                os_reserve_bytes,
            } => write!(
                f,
                "insufficient unified memory headroom: requested {:.2} MiB, available {:.2} GiB, OS reserve {:.2} GiB",
                *requested_bytes as f64 / MIB as f64,
                *available_bytes as f64 / GIB as f64,
                *os_reserve_bytes as f64 / GIB as f64
            ),
        }
    }
}

impl std::error::Error for MemoryGuardError {}

#[derive(Debug, Clone)]
pub struct MemoryGuard {
    config: MemoryGuardConfig,
}

impl MemoryGuard {
    pub fn new(config: MemoryGuardConfig) -> Self {
        Self { config }
    }

    pub fn config(&self) -> &MemoryGuardConfig {
        &self.config
    }

    /// Returns `(profile, effective_total_bytes, os_reserve_bytes)` for `info`, using the
    /// same rules as `compute_budget_from_info`. The profile ceiling is
    /// `effective_total_bytes.saturating_sub(os_reserve_bytes)`.
    pub fn resolve_profile_and_limits(&self, info: &HostMemInfo) -> (MemoryProfile, u64, u64) {
        let effective_total_bytes = match self.config.max_mem_bytes {
            Some(cap) => cap.min(info.mem_total_bytes),
            None => info.mem_total_bytes,
        };
        let profile = if effective_total_bytes <= 72 * GIB {
            MemoryProfile::Spark64GB
        } else {
            MemoryProfile::Spark128GB
        };
        (profile, effective_total_bytes, self.resolve_os_reserve(info))
    }

    pub fn compute_budget(&self, weights_bytes: u64) -> Result<MemoryBudget, MemoryGuardError> {
        let info =
            HostMemInfo::read_proc_meminfo().map_err(|e| MemoryGuardError::Io(e.to_string()))?;
        self.compute_budget_from_info(&info, weights_bytes)
    }

    pub fn compute_budget_from_info(
        &self,
        info: &HostMemInfo,
        weights_bytes: u64,
    ) -> Result<MemoryBudget, MemoryGuardError> {
        let effective_total_bytes = match self.config.max_mem_bytes {
            Some(cap) => cap.min(info.mem_total_bytes),
            None => info.mem_total_bytes,
        };

        let profile = if effective_total_bytes <= 72 * GIB {
            MemoryProfile::Spark64GB
        } else {
            MemoryProfile::Spark128GB
        };

        let os_reserve_bytes = self.config.os_reserve_bytes.unwrap_or(match profile {
            MemoryProfile::Spark64GB => 8 * GIB,
            MemoryProfile::Spark128GB => 12 * GIB,
        });

        let profile_ceiling = effective_total_bytes.saturating_sub(os_reserve_bytes);
        let live_ceiling = info.mem_available_bytes.saturating_sub(os_reserve_bytes);
        let hard_ceiling_bytes = profile_ceiling.min(live_ceiling);

        let mut warnings = Vec::new();
        let used_elsewhere = info
            .mem_total_bytes
            .saturating_sub(info.mem_available_bytes);
        if used_elsewhere > 16 * GIB {
            warnings.push(format!(
                "Co-resident processes are using {:.1} GiB ({:.1} GiB MemAvailable); KV arena capped accordingly",
                used_elsewhere as f64 / GIB as f64,
                info.mem_available_bytes as f64 / GIB as f64
            ));
        }
        if info.mem_available_bytes <= os_reserve_bytes {
            warnings.push(format!(
                "MemAvailable ({:.2} GiB) is at or below OS reserve ({:.2} GiB)",
                info.mem_available_bytes as f64 / GIB as f64,
                os_reserve_bytes as f64 / GIB as f64
            ));
        }

        if weights_bytes > hard_ceiling_bytes {
            return Err(MemoryGuardError::WeightsExceedCeiling {
                weights_bytes,
                hard_ceiling_bytes,
            });
        }

        let kv_arena_bytes = hard_ceiling_bytes.saturating_sub(weights_bytes);

        Ok(MemoryBudget {
            profile,
            effective_total_bytes,
            os_reserve_bytes,
            current_available_bytes: info.mem_available_bytes,
            hard_ceiling_bytes,
            weights_bytes,
            kv_arena_bytes,
            warnings,
        })
    }

    pub fn check_headroom(&self, additional_bytes: u64) -> Result<HostMemInfo, MemoryGuardError> {
        let info =
            HostMemInfo::read_proc_meminfo().map_err(|e| MemoryGuardError::Io(e.to_string()))?;
        let os_reserve_bytes = self.resolve_os_reserve(&info);
        self.check_headroom_from_info(&info, os_reserve_bytes, additional_bytes)?;
        Ok(info)
    }

    pub fn check_headroom_from_info(
        &self,
        info: &HostMemInfo,
        os_reserve_bytes: u64,
        additional_bytes: u64,
    ) -> Result<(), MemoryGuardError> {
        let safe_free = info.mem_available_bytes.saturating_sub(os_reserve_bytes);
        if additional_bytes > safe_free {
            return Err(MemoryGuardError::InsufficientHeadroom {
                requested_bytes: additional_bytes,
                available_bytes: info.mem_available_bytes,
                os_reserve_bytes,
            });
        }
        Ok(())
    }

    fn resolve_os_reserve(&self, info: &HostMemInfo) -> u64 {
        let effective_total = match self.config.max_mem_bytes {
            Some(cap) => cap.min(info.mem_total_bytes),
            None => info.mem_total_bytes,
        };
        self.config.os_reserve_bytes.unwrap_or({
            if effective_total <= 72 * GIB {
                8 * GIB
            } else {
                12 * GIB
            }
        })
    }

    /// Recommends a safe default `max_seq_len` for 64 GB and 128 GB unified-memory systems
    /// based on available KV headroom, preventing OOM / swap thrashing.
    pub fn recommend_max_seq_len(budget: &MemoryBudget, use_spec: bool) -> usize {
        Self::recommend_max_seq_len_for_copies(budget, use_spec, 1)
    }

    /// Default prefix-cache conversations (live + stored) for a memory profile.
    pub fn default_prefix_slots(budget: &MemoryBudget) -> usize {
        match budget.profile {
            MemoryProfile::Spark64GB => 1,
            MemoryProfile::Spark128GB => 2,
        }
    }

    /// Like `recommend_max_seq_len`, with the per-token KV budget shared by `kv_copies`
    /// full KV states (the live state plus stored prefix-cache snapshots).
    pub fn recommend_max_seq_len_for_copies(budget: &MemoryBudget, use_spec: bool, kv_copies: usize) -> usize {
        let safety_and_fixed = 2 * GIB + 512 * MIB;
        let usable = budget.kv_arena_bytes.saturating_sub(safety_and_fixed);
        let per_copy: u64 = if use_spec { 44 * 1024 } else { 32 * 1024 };
        let bytes_per_tok = per_copy * kv_copies.max(1) as u64;
        let max_by_mem = (usable / bytes_per_tok) as usize;
        let profile_cap = match budget.profile {
            MemoryProfile::Spark64GB => 16384,
            MemoryProfile::Spark128GB => 32768,
        };
        let target = max_by_mem.min(profile_cap);
        for &tier in &[32768usize, 16384, 8192, 4096, 2048] {
            if target >= tier {
                return tier;
            }
        }
        2048
    }
}

/// Qwen4-35B-A3B memory model (unified LPDDR5X).
///
/// All figures are exact byte counts derived from the checkpoint headers and the state
/// layout the engine will allocate per lane:
/// * active text weights: 40 layers of dense BF16 + 256 NVFP4 experts + the FP8 PLE
///   n-gram shards (vision and MTP tensors are excluded); `--fp8-dense` quantizes every
///   BF16 matrix (including the untied `lm_head`) but keeps `embed_tokens` BF16.
/// * optional DFlash2 drafter: BF16 (or FP8) weights + the shared NVFP4 head + the
///   fixed 2,048-token ring-buffer KV.
/// * fixed per-lane state: FP32 DeltaNet S-matrices, DeltaNet and dilated-PLE conv
///   histories, the QSA tail and the n-gram ids.
/// * growing per-token state: attention KV plus the QSA compressed indexer keys.
pub mod qwen4 {
    use super::{GIB, MIB};

    /// Active text weights (dense BF16 + NVFP4 experts + FP8 PLE shards).
    pub const ACTIVE_TEXT_WEIGHTS_BF16_BYTES: u64 = 44_250_802_716;
    /// Active text weights after `--fp8-dense`.
    pub const ACTIVE_TEXT_WEIGHTS_FP8_DENSE_BYTES: u64 = 41_934_009_756;
    /// Every BF16 dense tensor (embed + lm head + projections + norms).
    pub const BF16_DENSE_BYTES: u64 = 5_650_704_640;
    /// The untied token embedding table (kept BF16 by `--fp8-dense`).
    pub const EMBED_TOKENS_BF16_BYTES: u64 = 1_017_118_720;

    /// DFlash2 drafter weights, BF16 (81 tensors).
    pub const DRAFTER_WEIGHTS_BF16_BYTES: u64 = 790_317_568;
    /// DFlash2 drafter weights, FP8.
    pub const DRAFTER_WEIGHTS_FP8_BYTES: u64 = 395_158_784;
    /// Shared NVFP4 LM head used by the drafter (weights + block scales).
    pub const DRAFTER_SHARED_HEAD_NVFP4_BYTES: u64 = 286_064_640;
    /// 2,048-token drafter KV ring buffer (5 layers x 2 kv heads x 128 dim x K/V x BF16).
    pub const DRAFTER_KV_RING_BYTES: u64 = 10 * MIB;

    /// FP32 DeltaNet state [30 layers, 32 heads, 128, 128] = 60.00 MiB.
    pub const DELTANET_STATE_BYTES: u64 = 62_914_560;
    /// BF16 DeltaNet conv history [30, 8192, 3] = 1.41 MiB.
    pub const DELTANET_CONV_BYTES: u64 = 1_474_560;
    /// BF16 dilated PLE conv history [8192, 9] = 147.5 KiB.
    pub const PLE_CONV_STATE_BYTES: u64 = 147_456;
    /// QSA full-attention tail (compressed indexer head state).
    pub const QSA_TAIL_BYTES: u64 = 75 * 1024;
    /// n-gram id bookkeeping.
    pub const NGRAM_ID_STATE_BYTES: u64 = 16;

    /// Fixed state allocated once per lane.
    pub const FIXED_STATE_PER_LANE_BYTES: u64 = DELTANET_STATE_BYTES
        + DELTANET_CONV_BYTES
        + PLE_CONV_STATE_BYTES
        + QSA_TAIL_BYTES
        + NGRAM_ID_STATE_BYTES;

    /// Attention KV per generated token.
    pub const ATTN_KV_BYTES_PER_TOKEN: u64 = 20_480;
    /// QSA compressed indexer keys per generated token.
    pub const QSA_INDEXER_BYTES_PER_TOKEN: u64 = 640;
    /// Growing state per generated token (20.63 KiB).
    pub const STATE_BYTES_PER_TOKEN: u64 = ATTN_KV_BYTES_PER_TOKEN + QSA_INDEXER_BYTES_PER_TOKEN;

    pub const SAFETY_BYTES: u64 = 2 * GIB + 512 * MIB;

    /// Hard cap on the advertised context length.
    pub const MAX_CONTEXT_TOKENS: usize = 1_048_576;

    /// Bytes of growing state for `tokens` tokens (lane independent).
    pub fn context_state_bytes(tokens: usize) -> u64 {
        tokens as u64 * STATE_BYTES_PER_TOKEN
    }

    /// Fixed state for `lanes` live lanes.
    pub fn fixed_state_bytes(lanes: usize) -> u64 {
        lanes.max(1) as u64 * FIXED_STATE_PER_LANE_BYTES
    }

    /// GiB hourly convenience.
    pub fn gib(bytes: u64) -> f64 {
        bytes as f64 / GIB as f64
    }
}

/// Per-lane state geometry for the selected checkpoint.
#[derive(Clone, Copy, Debug)]
pub struct Qwen4StateLayout {
    pub fixed: u64,
    pub per_token: u64,
    pub context_limit: usize,
}

/// Result of sizing a Qwen4 run for a given memory ceiling.
#[derive(Debug, Clone, PartialEq)]
pub struct Qwen4MemoryBudget {
    pub total_bytes: u64,
    pub os_reserve_bytes: u64,
    pub weights_bytes: u64,
    pub drafter_bytes: u64,
    pub lanes: usize,
    pub safety_bytes: u64,
    pub fixed_state_bytes: u64,
    pub state_bytes_per_token: u64,
    pub available_state_bytes: u64,
    pub max_context_tokens: usize,
}

impl Qwen4MemoryBudget {
    /// Fixed and growing state across all lanes at `tokens` tokens per lane.
    pub fn state_bytes_at(&self, tokens: usize) -> u64 {
        self.fixed_state_bytes + tokens as u64 * self.state_bytes_per_token * self.lanes as u64
    }
}

impl MemoryGuard {
    /// Active Qwen4 text weights (vision/MTP excluded) for the requested dense mode.
    pub fn qwen4_active_text_weights_bytes(fp8_dense: bool) -> u64 {
        if fp8_dense {
            qwen4::ACTIVE_TEXT_WEIGHTS_FP8_DENSE_BYTES
        } else {
            qwen4::ACTIVE_TEXT_WEIGHTS_BF16_BYTES
        }
    }

    /// DFlash2 drafter footprint: weights + shared NVFP4 head + fixed KV ring.
    pub fn qwen4_drafter_bytes(fp8_dense: bool) -> u64 {
        let weights = if fp8_dense {
            qwen4::DRAFTER_WEIGHTS_FP8_BYTES
        } else {
            qwen4::DRAFTER_WEIGHTS_BF16_BYTES
        };
        weights + qwen4::DRAFTER_SHARED_HEAD_NVFP4_BYTES + qwen4::DRAFTER_KV_RING_BYTES
    }

    /// Fixed state per live lane.
    pub fn qwen4_fixed_state_per_lane_bytes() -> u64 {
        qwen4::FIXED_STATE_PER_LANE_BYTES
    }

    /// Growing state per token.
    pub fn qwen4_state_bytes_per_token() -> u64 {
        qwen4::STATE_BYTES_PER_TOKEN
    }

    /// Sizes a Qwen4 run for a total unified-memory ceiling.
    ///
    /// `os_reserve_bytes` mirrors the Anti-Zombie reserve (8 GiB at 64 GB, 12 GiB at
    /// 128 GB) and `safety_bytes` keeps 2.5 GiB of slab/scratch headroom free. That also
    /// covers the Qwen4 8,192-row prefill scratch (about 2.31 GiB), so widening the Qwen4
    /// outer chunk from 4,096 to 8,192 tokens needs no change to either memory profile.
    pub fn qwen4_budget(
        total_bytes: u64,
        os_reserve_bytes: u64,
        weights_bytes: u64,
        drafter_bytes: u64,
        lanes: usize,
    ) -> Qwen4MemoryBudget {
        Qwen4StateLayout {
            fixed: qwen4::FIXED_STATE_PER_LANE_BYTES,
            per_token: qwen4::STATE_BYTES_PER_TOKEN,
            context_limit: qwen4::MAX_CONTEXT_TOKENS,
        }
        .budget(
            total_bytes,
            os_reserve_bytes,
            weights_bytes,
            drafter_bytes,
            lanes,
        )
    }
}

impl Qwen4StateLayout {
    pub fn budget(
        self,
        total_bytes: u64,
        os_reserve_bytes: u64,
        weights_bytes: u64,
        drafter_bytes: u64,
        lanes: usize,
    ) -> Qwen4MemoryBudget {
        let lanes = lanes.max(1);
        let safety_bytes = qwen4::SAFETY_BYTES;
        let fixed_state_bytes = self.fixed.saturating_mul(lanes as u64);
        let available_state_bytes = total_bytes
            .saturating_sub(os_reserve_bytes)
            .saturating_sub(weights_bytes)
            .saturating_sub(drafter_bytes)
            .saturating_sub(safety_bytes)
            .saturating_sub(fixed_state_bytes);
        let per_token = self.per_token.saturating_mul(lanes as u64);
        let max_context_tokens = available_state_bytes
            .checked_div(per_token)
            .unwrap_or(0)
            .min(self.context_limit.min(qwen4::MAX_CONTEXT_TOKENS) as u64)
            as usize;
        Qwen4MemoryBudget {
            total_bytes,
            os_reserve_bytes,
            weights_bytes,
            drafter_bytes,
            lanes,
            safety_bytes,
            fixed_state_bytes,
            state_bytes_per_token: self.per_token,
            available_state_bytes,
            max_context_tokens,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_proc_meminfo_and_reads_live() {
        let sample = "\
MemTotal:       126877696 kB
MemFree:         8000000 kB
MemAvailable:   40894464 kB
SwapTotal:      15728636 kB
SwapFree:       15728636 kB
";
        let parsed = HostMemInfo::parse(sample).unwrap();
        assert_eq!(parsed.mem_total_bytes, 126_877_696 * 1024);
        assert_eq!(parsed.mem_available_bytes, 40_894_464 * 1024);

        let live = HostMemInfo::read_proc_meminfo().unwrap();
        assert!(live.mem_total_bytes > 0);
        assert!(live.mem_available_bytes > 0);
    }

    #[test]
    fn simulated_64gb_cap_and_rejection() {
        let info = HostMemInfo {
            mem_total_bytes: 121 * GIB,
            mem_available_bytes: 50 * GIB,
            swap_total_bytes: 15 * GIB,
            swap_free_bytes: 15 * GIB,
        };
        let guard = MemoryGuard::new(MemoryGuardConfig {
            max_mem_bytes: Some(64 * GIB),
            os_reserve_bytes: None,
        });
        let budget = guard.compute_budget_from_info(&info, 20 * GIB).unwrap();
        assert_eq!(budget.profile, MemoryProfile::Spark64GB);
        assert_eq!(budget.os_reserve_bytes, 8 * GIB);
        // min(64-8=56, 50-8=42) = 42 GiB ceiling -> 22 GiB KV arena
        assert_eq!(budget.hard_ceiling_bytes, 42 * GIB);
        assert_eq!(budget.kv_arena_bytes, 22 * GIB);

        let err = guard
            .compute_budget_from_info(&info, 43 * GIB)
            .unwrap_err();
        assert!(matches!(err, MemoryGuardError::WeightsExceedCeiling { .. }));

        let headroom_err = guard
            .check_headroom_from_info(&info, 8 * GIB, 43 * GIB)
            .unwrap_err();
        assert!(matches!(
            headroom_err,
            MemoryGuardError::InsufficientHeadroom { .. }
        ));
    }

    #[test]
    fn recommends_safe_max_seq_len_for_64gb_and_128gb() {
        let info64 = HostMemInfo {
            mem_total_bytes: 64 * GIB,
            mem_available_bytes: 58 * GIB,
            swap_total_bytes: 0,
            swap_free_bytes: 0,
        };
        let guard = MemoryGuard::new(MemoryGuardConfig::default());
        let b64 = guard.compute_budget_from_info(&info64, 20 * GIB).unwrap();
        assert_eq!(MemoryGuard::recommend_max_seq_len(&b64, true), 16384);

        let tight64 = HostMemInfo {
            mem_total_bytes: 64 * GIB,
            mem_available_bytes: 31 * GIB,
            swap_total_bytes: 0,
            swap_free_bytes: 0,
        };
        let bt = guard.compute_budget_from_info(&tight64, 20 * GIB).unwrap();
        assert_eq!(MemoryGuard::recommend_max_seq_len(&bt, true), 8192);

        let info128 = HostMemInfo {
            mem_total_bytes: 121 * GIB,
            mem_available_bytes: 110 * GIB,
            swap_total_bytes: 0,
            swap_free_bytes: 0,
        };
        let b128 = guard.compute_budget_from_info(&info128, 20 * GIB).unwrap();
        assert_eq!(MemoryGuard::recommend_max_seq_len(&b128, true), 32768);
    }
    #[test]
    fn qwen4_state_layout_matches_declared_totals() {
        // Fixed per-lane state: 60 MiB DeltaNet + 1.41 MiB conv + 147.5 KiB PLE + QSA.
        assert_eq!(qwen4::DELTANET_STATE_BYTES, 60 * MIB);
        assert_eq!(qwen4::DELTANET_STATE_BYTES, 30 * 32 * 128 * 128 * 4);
        assert_eq!(qwen4::DELTANET_CONV_BYTES, 30 * 8192 * 3 * 2);
        assert_eq!(qwen4::PLE_CONV_STATE_BYTES, 8192 * 9 * 2);
        assert_eq!(MemoryGuard::qwen4_fixed_state_per_lane_bytes(), 64_613_392);
        assert!(
            (MemoryGuard::qwen4_fixed_state_per_lane_bytes() as f64 / MIB as f64 - 61.62).abs()
                < 0.01
        );

        // Growing state: 20,480 B/tok KV + 640 B/tok QSA indexer = 20.63 KiB/tok.
        assert_eq!(MemoryGuard::qwen4_state_bytes_per_token(), 21_120);
        assert_eq!(qwen4::context_state_bytes(262_144), 5_536_481_280); // 5.16 GiB
        assert_eq!(qwen4::context_state_bytes(1_048_576), 22_145_925_120); // 20.63 GiB
        assert_eq!(qwen4::context_state_bytes(262_144), 5 * GIB + 160 * MIB);
        assert_eq!(qwen4::context_state_bytes(1_048_576), 20 * GIB + 640 * MIB);
    }

    #[test]
    fn qwen4_weight_and_drafter_budgets() {
        let bf16 = MemoryGuard::qwen4_active_text_weights_bytes(false);
        let fp8 = MemoryGuard::qwen4_active_text_weights_bytes(true);
        assert_eq!(bf16, qwen4::ACTIVE_TEXT_WEIGHTS_BF16_BYTES);
        assert_eq!(
            fp8,
            bf16 - (qwen4::BF16_DENSE_BYTES - qwen4::EMBED_TOKENS_BF16_BYTES) / 2
        );
        assert!(fp8 < bf16);
        // 41.21 GiB BF16 and ~39.06 GiB with --fp8-dense.
        assert!((qwen4::gib(bf16) - 41.21).abs() < 0.01);
        assert!((qwen4::gib(fp8) - 39.06).abs() < 0.02);

        let d_bf16 = MemoryGuard::qwen4_drafter_bytes(false);
        let d_fp8 = MemoryGuard::qwen4_drafter_bytes(true);
        assert_eq!(d_bf16, 790_317_568 + 286_064_640 + 10 * MIB);
        assert_eq!(d_fp8, 395_158_784 + 286_064_640 + 10 * MIB);
        assert_eq!(qwen4::DRAFTER_KV_RING_BYTES, 10 * MIB);
        assert!((qwen4::gib(d_bf16) - 1.01).abs() < 0.01);
    }

    #[test]
    fn qwen4_context_budgets_at_64_and_128_gib() {
        let weights = MemoryGuard::qwen4_active_text_weights_bytes(true);
        let drafter = MemoryGuard::qwen4_drafter_bytes(false);
        let b128 = MemoryGuard::qwen4_budget(128 * GIB, 12 * GIB, weights, drafter, 1);
        // A 128 GiB machine reaches the 1M-token architectural cap.
        assert_eq!(b128.max_context_tokens, qwen4::MAX_CONTEXT_TOKENS);
        assert_eq!(b128.lanes, 1);
        assert_eq!(
            b128.state_bytes_at(1_048_576),
            b128.fixed_state_bytes + 22_145_925_120
        );

        let b64 = MemoryGuard::qwen4_budget(64 * GIB, 8 * GIB, weights, drafter, 1);
        // 64 GiB still fits beyond the 262K tier but not 1M.
        assert!(b64.max_context_tokens >= 262_144);
        assert!(b64.max_context_tokens < 1_048_576);
        assert!(b64.max_context_tokens > b64.lanes);
        // 262K fits comfortably in the 64 GiB budget.
        assert!(b64.state_bytes_at(262_144) <= b64.available_state_bytes);

        // Two lanes halve the per-lane context budget.
        let b64_two = MemoryGuard::qwen4_budget(64 * GIB, 8 * GIB, weights, drafter, 2);
        assert_eq!(
            b64_two.fixed_state_bytes,
            2 * MemoryGuard::qwen4_fixed_state_per_lane_bytes()
        );
        assert!(b64_two.max_context_tokens < b64.max_context_tokens);
        assert!(b64_two.max_context_tokens >= 131_072);
    }
}
