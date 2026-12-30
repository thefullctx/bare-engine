//! Execution modes: BARE EXACT (the default) and BARE FAST (opt-in).
//!
//! **EXACT** is BARE's guarantee: for the same weights and flags, greedy output is
//! bit-for-bit identical to the pinned reference hashes. Every EXACT kernel is
//! checked byte for byte against the kernel it replaces.
//!
//! **FAST** may run kernels that sum in a different order (for example tensor-core
//! prefill), at the same precision: identical weight and activation formats, FP32
//! or wider accumulation wherever EXACT accumulates in FP32, and no fast-math or
//! approximate functions. FAST never lowers precision. It is deterministic run to
//! run and pinned by its own reference hashes. An operation with no FAST kernel
//! runs its EXACT kernel, and EXACT never runs a FAST kernel.

use std::fmt;

/// Which kernels may run: byte-identical only, or also same-precision reorderings.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum ExecMode {
    /// Bit-for-bit identical to the reference. The default.
    #[default]
    Exact,
    /// Same precision; operations may sum in a different order. Opt-in only.
    Fast,
}

/// Operations that have a FAST (reordered, same-precision) kernel in this build.
pub const FAST_OPS: &[&str] = &[
    "hc_down_silu_prefill",
    "hc_up_mix_prefill",
    "deltanet_wy_prefill",
];

/// Operations reordered by [`ExecMode::Fast`] in the Muse Glimmer engine. The
/// MMA kernels serve prefill, decode, verification and drafting.
pub const MUSE_FAST_OPS: &[&str] = &["muse_w4a16_mma", "muse_nvfp4_mlp_mma", "muse_flash_prefill"];

/// Operations reordered by [`ExecMode::Fast`] in the NemoChonk engine: the DSA indexer of
/// prefill passes from 16 tokens on.
pub const NEMOCHONK_FAST_OPS: &[&str] = &["dsa-indexer-tc"];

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
        assert_eq!(fast, "mode=fast; dense=bf16; reordered-ops=hc_down_silu_prefill,hc_up_mix_prefill,deltanet_wy_prefill");
        assert_eq!(ExecMode::Fast.reordered_ops(), FAST_OPS);
    }
}
