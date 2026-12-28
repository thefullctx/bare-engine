//! Direct checkpoint binding, memory planning and dense hybrid CUDA inference.
mod archive;
pub(crate) use archive::TextIndex;
pub mod config;
mod engine;
mod mtp;
pub use mtp::{parse_mtp_depth,MtpBinding, MAX_MTP_DEPTH,MTP_FILE};
pub mod v2_adapter;
mod weights;
pub use archive::{is_relative_shard_path, is_text_tensor, Qwen35Archive};
pub use config::{LayerType, Qwen35Config};
pub use engine::{Qwen35Engine, PREFILL_CHUNK};
pub use weights::*;

/// Both terminators in the checkpoint's generation_config.json.
pub fn is_generation_eos(token: u32) -> bool {
    matches!(token, 248_046 | 248_044)
}

use bare_runtime::mem_guard::{MemoryBudget, MemoryGuard, MemoryGuardError};
use config::*;

#[derive(Debug, Clone)]
pub struct MemoryEstimate {
    pub weights_bytes: u64,
    /// Includes per-tensor padding. Allocate this many bytes for `BoundTensor::offset`.
    pub weight_arena_bytes: u64,
    pub kv_bytes: u64,
    pub recurrent_bytes: u64,
    pub conv_history_bytes: u64,
    pub scratch_bytes: u64,
    /// Full FP32 score row written by the device head.
    pub logits_bytes: u64,
    /// Persistent CPU copy exposed by `logits()`, charged to the GB10 shared budget.
    pub host_logits_bytes: u64,
    pub alignment_bytes: u64,
    /// Persistent allocations after loading.
    pub total_bytes: u64,
    /// Largest set of coexisting allocations while streaming target or drafter weights.
    pub upload_peak_bytes: u64,
}

/// Four BF16 hidden slabs and three FP32-sized intermediate slabs. The engine
/// overlays gate/up or attention operands on the first intermediate slab and
/// uses the last two for projection packing or attention partials, in order.
pub const SCRATCH_BYTES_PER_ROW: u64 = ((2 * HIDDEN + 3 * INTERMEDIATE) * 4) as u64;

impl Qwen35Binding<'_> {
    /// An optional second layout for one-token target projections. Reserve
    /// it only from spare capacity after the required allocations fit.
    pub fn decode_cache_bytes(&self, estimate: &MemoryEstimate, budget: &MemoryBudget) -> u64 {
        let bytes: u64 = self.tensors().iter().filter_map(BoundTensor::decode_layout)
            .map(|layout| layout.bytes()).sum();
        if bytes <= budget.hard_ceiling_bytes.saturating_sub(estimate.total_bytes.max(estimate.upload_peak_bytes)) {
            bytes
        } else {
            0
        }
    }

    /// Plan one live sequence, one BF16 three-sample history per convolution,
    /// FP32 recurrent matrices and calibrated E4M3 KV. Category arenas start
    /// at 256-byte boundaries; streaming attention has no context-sized scratch.
    pub fn estimate(&self, context: usize, chunk: usize) -> Result<MemoryEstimate, String> {
        let full = self
            .weights()
            .layers
            .iter()
            .filter(|l| matches!(l.attention, Attention::Full(_)))
            .count() as u64;
        let linear = self.weights().layers.len() as u64 - full;
        let kv_per_position = full * (2 * KV_HEADS * HEAD_DIM) as u64;
        let kv_bytes = (context as u64)
            .checked_mul(kv_per_position)
            .ok_or("context KV size overflow")?;
        if context == 0 || context > self.max_context {
            return Err(format!(
                "context {context} outside 1..={}",
                self.max_context
            ));
        }
        if chunk == 0 {
            return Err("chunk must be positive".into());
        }
        let scratch_bytes = (chunk as u64)
            .checked_mul(SCRATCH_BYTES_PER_ROW)
            .ok_or("chunk scratch size overflow")?;
        let recurrent_bytes =
            linear * (LINEAR_VALUE_HEADS * LINEAR_KEY_DIM * LINEAR_VALUE_DIM * 4) as u64;
        let conv_history_bytes = linear * (CONV_CHANNELS * (CONV_TAPS - 1) * 2) as u64;
        let logits_bytes = (VOCAB * 4) as u64;
        let host_logits_bytes = logits_bytes;
        let mut total_bytes = self
            .weight_arena
            .checked_add(host_logits_bytes)
            .ok_or("total memory size overflow")?;
        let mut alignment_bytes = self.weight_arena - self.weight_payload;
        for bytes in [
            kv_bytes,
            recurrent_bytes,
            conv_history_bytes,
            scratch_bytes,
            logits_bytes,
        ] {
            let reserved = weights::aligned(bytes)?;
            total_bytes = total_bytes
                .checked_add(reserved)
                .ok_or("total memory size overflow")?;
            alignment_bytes += reserved - bytes;
        }
        Ok(MemoryEstimate {
            weights_bytes: self.weight_payload,
            weight_arena_bytes: self.weight_arena,
            kv_bytes,
            recurrent_bytes,
            conv_history_bytes,
            scratch_bytes,
            logits_bytes,
            alignment_bytes,
            host_logits_bytes,
            total_bytes,
            upload_peak_bytes: self.weight_arena
                .checked_add(self.staging_bytes() as u64)
                .ok_or("target upload size overflow")?,
        })
    }
}

impl MemoryEstimate {
    /// Optional target-only scales, allocated after upload from spare capacity.
    /// Prefix checkpoints can reclaim these bytes.
    pub fn decode_scale_bytes(&self, budget: &MemoryBudget) -> Option<usize> {
        let bytes = FIRST_FP8_MLP * bare_cuda::qwen35_kernels::MlpScales::BYTES;
        (budget.hard_ceiling_bytes.checked_sub(self.total_bytes)? >= bytes as u64).then_some(bytes)
    }

    pub fn check_budget(&self, budget: &MemoryBudget) -> Result<(), String> {
        if self.total_bytes.max(self.upload_peak_bytes) > budget.hard_ceiling_bytes {
            return Err(self.shortfall(budget.hard_ceiling_bytes));
        }
        Ok(())
    }

    fn shortfall(&self, available: u64) -> String {
        format!(
            "Qwen35 requires {} bytes, available {available} bytes after OS reserve",
            self.total_bytes.max(self.upload_peak_bytes)
        )
    }

    /// Use the same preflight for inspect and immediately before device allocation.
    pub fn guarded_budget(&self, guard: &MemoryGuard) -> Result<MemoryBudget, String> {
        let budget = guard
            .compute_budget(self.weight_arena_bytes)
            .map_err(|e| match e {
                MemoryGuardError::WeightsExceedCeiling {
                    hard_ceiling_bytes, ..
                } => self.shortfall(hard_ceiling_bytes),
                e => e.to_string(),
            })?;
        self.check_budget(&budget)?;
        Ok(budget)
    }
}

#[cfg(test)]
mod tests;
