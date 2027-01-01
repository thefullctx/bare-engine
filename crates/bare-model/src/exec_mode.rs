//! Execution modes: BARE EXACT (the default) and BARE FAST (opt-in).
//!
//! **EXACT** is BARE's guarantee: for the same weights and flags, greedy output is
//! bit-for-bit identical to the pinned reference hashes. It never lowers precision or
//! approximates. Every EXACT kernel is checked byte for byte against the kernel it
//! replaces.
//!
//! **FAST** may run deterministic tensor-core kernels that sum in a different order,
//! and may quantize activations with dynamic block or row scales to match native
//! `sm_121a` weight formats (`W8A8` FP8/MXFP8, `W4A4` MXFP4). It accumulates in FP32
//! or wider wherever EXACT accumulates in FP32, and uses no fast-math or approximate
//! functions. It is deterministic run to run and pinned by its own reference hashes.
//! An operation with no FAST kernel runs its EXACT kernel, and EXACT never runs a
//! FAST kernel.

use std::fmt;

/// Which kernels may run: byte-identical only, or also reordered and activation-quantized ones.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum ExecMode {
    /// Bit-for-bit identical to the reference. The default.
    #[default]
    Exact,
    /// Operations may sum in a different order or quantize activations to the format of their
    /// weights. Opt-in only.
    Fast,
}

/// Operations that have a FAST (reordered or activation-quantized) kernel in this build.
pub const FAST_OPS: &[&str] = &[
    "hc_down_silu_prefill",
    "hc_up_mix_prefill",
    "deltanet_wy_prefill",
    "qwen4_dense_w8a8_prefill",
];

/// Operations reordered by [`ExecMode::Fast`] in the Muse Glimmer engine. The
/// MMA kernels serve prefill, decode, verification and drafting.
pub const MUSE_FAST_OPS: &[&str] = &["muse_w4a16_mma", "muse_nvfp4_mlp_mma", "muse_flash_prefill"];

/// Operations changed by [`ExecMode::Fast`] in the NemoChonk engine, all in prefill passes: the
/// DSA indexer on tensor cores, W8A8 dense layers, W4A4 routed experts, and 8-warp sparse MQA.
pub const NEMOCHONK_FAST_OPS: &[&str] = &[
    "dsa-indexer-tc",
    "mxfp8-w8a8-mma",
    "mxfp4-w4a4-moe",
    "dsa-mqa-fast",
];

/// [`NEMOCHONK_FAST_OPS`] plus `mxfp8-lm-head` when `fp8_lm_head` is enabled in `FAST` mode.
pub const NEMOCHONK_FAST_OPS_FP8_LM_HEAD: &[&str] = &[
    "dsa-indexer-tc",
    "mxfp8-w8a8-mma",
    "mxfp4-w4a4-moe",
    "dsa-mqa-fast",
    "mxfp8-lm-head",
];

/// Returns the reordered-op list for NemoChonk in `FAST` mode.
pub const fn nemochonk_fast_ops(fp8_lm_head: bool) -> &'static [&'static str] {
    if fp8_lm_head {
        NEMOCHONK_FAST_OPS_FP8_LM_HEAD
    } else {
        NEMOCHONK_FAST_OPS
    }
}

impl ExecMode {
    /// Parses a `--mode` value: `exact` or `fast` (case-insensitive).
    pub fn parse(value: &str) -> Result<Self, String> {
        match value.to_ascii_lowercase().as_str() {
            "exact" => Ok(Self::Exact),
            "fast" => Ok(Self::Fast),
            other => Err(format!("--mode must be exact or fast, got {other:?}")),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Exact => "exact",
            Self::Fast => "fast",
        }
    }

    /// Operations that run a reordered kernel in this mode (always empty for EXACT).
    pub fn reordered_ops(self) -> &'static [&'static str] {
        match self {
            Self::Exact => &[],
            Self::Fast => FAST_OPS,
        }
    }

    /// The `X-Bare-Execution` value: mode, dense-weight precision and reordered ops,
    /// e.g. `mode=exact; dense=fp8; reordered-ops=none`.
    pub fn execution_label(self, fp8_dense: bool) -> String {
        self.execution_label_with_dense(if fp8_dense { "fp8" } else { "bf16" })
    }

    pub fn execution_label_with_dense(self, dense: &str) -> String {
        self.execution_label_with_ops(dense, self.reordered_ops())
    }

    /// The label of an engine with reordered operations of its own.
    pub fn execution_label_with_ops(self, dense: &str, ops: &[&str]) -> String {
        let ops = if ops.is_empty() { "none".to_owned() } else { ops.join(",") };
        format!("mode={}; dense={dense}; reordered-ops={ops}", self.as_str())
    }
}

impl fmt::Display for ExecMode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exact_is_the_default_and_never_reorders() {
        assert_eq!(ExecMode::default(), ExecMode::Exact);
        assert!(ExecMode::Exact.reordered_ops().is_empty());
    }

    #[test]
    fn parses_both_modes_and_rejects_others() {
        assert_eq!(ExecMode::parse("exact"), Ok(ExecMode::Exact));
        assert_eq!(ExecMode::parse("FAST"), Ok(ExecMode::Fast));
        assert!(ExecMode::parse("lossy").is_err());
        assert!(ExecMode::parse("").is_err());
    }

    #[test]
    fn execution_label_names_mode_precision_and_ops() {
        assert_eq!(
            ExecMode::Exact.execution_label(true),
            "mode=exact; dense=fp8; reordered-ops=none"
        );
        let fast = ExecMode::Fast.execution_label(false);
        assert_eq!(fast, "mode=fast; dense=bf16; reordered-ops=hc_down_silu_prefill,hc_up_mix_prefill,deltanet_wy_prefill,qwen4_dense_w8a8_prefill");
        assert_eq!(ExecMode::Fast.reordered_ops(), FAST_OPS);
    }
}
