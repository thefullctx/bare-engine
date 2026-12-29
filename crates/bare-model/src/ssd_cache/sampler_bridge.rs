use sha2::{Digest, Sha256};

use super::format::{RngAlgo, SamplerWire};
use crate::sampling::{Rng, SamplingParams, TokenHistory};

/// Live sampling state restored from a verified `.bckpt` [`SamplerWire`].
///
/// Note: `SamplingParams::stop` strings are request-supplied and are not persisted
/// in `SamplerWire`, so `params.stop` is restored empty.
#[derive(Debug, Clone)]
pub struct RestoredSampler {
    pub params: SamplingParams,
    pub rng: Option<Rng>,
    pub history: TokenHistory,
    pub prompt_len: u32,
}

/// Deterministic SHA-256 identifying the current build (package version, target arch,
/// target OS, and debug/release profile) for `BareCompatSpec::runtime_build_sha256`.
pub fn runtime_build_sha256() -> [u8; 32] {
    let mut hasher = Sha256::new();
    hasher.update(b"BARE-RUNTIME-BUILD-V2\0");
    hasher.update(env!("CARGO_PKG_NAME").as_bytes());
    hasher.update(b"\0");
    hasher.update(env!("CARGO_PKG_VERSION").as_bytes());
    hasher.update(b"\0");
    hasher.update(std::env::consts::ARCH.as_bytes());
    hasher.update(b"\0");
    hasher.update(std::env::consts::OS.as_bytes());
    hasher.update(b"\0");
    hasher.update(
        if cfg!(debug_assertions) {
            "debug"
        } else {
            "release"
        }
        .as_bytes(),
    );
    hasher.update(b"\0");
    hasher.update(option_env!("BARE_BUILD_ID").unwrap_or("").as_bytes());
    hasher.finalize().into()
}

/// Converts live sampling state into a canonical [`SamplerWire`] for `.bckpt` manifests.
///
/// - Rejects non-finite float parameters (`temperature`, `top_p`, `presence_penalty`,
///   `repetition_penalty`) and `top_k > u32::MAX as usize`.
/// - Uses `RngAlgo::SplitMix64` + `rng.raw_state()` when `rng` is `Some`;
///   `RngAlgo::GreedyNone` + `rng_state = 0` when `rng` is `None`.
/// - Snapshots `history` via `TokenHistory::snapshot_tokens()`.
pub fn sampler_to_wire(
    params: &SamplingParams,
    rng: Option<&Rng>,
    history: &TokenHistory,
    prompt_len: u32,
) -> Result<SamplerWire, String> {
    for (value, name) in [
        (params.temperature, "temperature"),
        (params.top_p, "top_p"),
        (params.presence_penalty, "presence_penalty"),
        (params.repetition_penalty, "repetition_penalty"),
    ] {
        if !value.is_finite() {
            return Err(format!("{name} must be finite"));
        }
    }
    let top_k = u32::try_from(params.top_k).map_err(|_| "top_k exceeds u32::MAX".to_string())?;
    let (history_enabled, prompt_only_tokens, generated_tokens) = history.snapshot_tokens();
    let (rng_algo, rng_state) = match rng {
        Some(r) => (RngAlgo::SplitMix64, r.raw_state()),
        None => (RngAlgo::GreedyNone, 0),
    };
    Ok(SamplerWire {
        rng_algo,
        rng_state,
        initial_seed: params.seed,
        temperature_bits: params.temperature.to_bits(),
        top_p_bits: params.top_p.to_bits(),
        top_k,
        presence_penalty_bits: params.presence_penalty.to_bits(),
        repetition_penalty_bits: params.repetition_penalty.to_bits(),
        prompt_len,
        history_enabled,
        prompt_only_tokens,
        generated_tokens,
    })
}

/// Reconstructs live sampling state from a verified [`SamplerWire`].
///
/// - Rejects non-finite float fields (`temperature_bits`, `top_p_bits`,
///   `presence_penalty_bits`, `repetition_penalty_bits`).
/// - Maps `RngAlgo::GreedyNone` -> `rng: None` and `RngAlgo::SplitMix64` ->
///   `Some(Rng::from_raw_state(wire.rng_state))`.
/// - Rebuilds `TokenHistory` via
///   `TokenHistory::from_snapshot(wire.history_enabled, &wire.prompt_only_tokens, &wire.generated_tokens)`.
/// - Restores `params.stop` as `Vec::new()` (caller supplies stop strings per request).
pub fn sampler_from_wire(wire: &SamplerWire) -> Result<RestoredSampler, String> {
    for (bits, name) in [
        (wire.temperature_bits, "temperature"),
        (wire.top_p_bits, "top_p"),
        (wire.presence_penalty_bits, "presence_penalty"),
        (wire.repetition_penalty_bits, "repetition_penalty"),
    ] {
        if !f32::from_bits(bits).is_finite() {
            return Err(format!("{name} must be finite"));
        }
    }
    let params = SamplingParams {
        temperature: f32::from_bits(wire.temperature_bits),
        top_p: f32::from_bits(wire.top_p_bits),
        top_k: wire.top_k as usize,
        min_p: 0.0,
        presence_penalty: f32::from_bits(wire.presence_penalty_bits),
        repetition_penalty: f32::from_bits(wire.repetition_penalty_bits),
        seed: wire.initial_seed,
        stop: Vec::new(),
    };
    let rng = match wire.rng_algo {
        RngAlgo::GreedyNone => None,
        RngAlgo::SplitMix64 => Some(Rng::from_raw_state(wire.rng_state)),
    };
    let history = TokenHistory::from_snapshot(
        wire.history_enabled,
        &wire.prompt_only_tokens,
        &wire.generated_tokens,
    )?;
    Ok(RestoredSampler {
        params,
        rng,
        history,
        prompt_len: wire.prompt_len,
    })
}

#[cfg(test)]
mod tests {
    use super::super::format::{decode_sampler_wire, encode_sampler_wire};
    use super::*;

    fn assert_params_bitwise_equal(a: &SamplingParams, b: &SamplingParams) {
        assert_eq!(a.temperature.to_bits(), b.temperature.to_bits());
        assert_eq!(a.top_p.to_bits(), b.top_p.to_bits());
        assert_eq!(a.top_k, b.top_k);
        assert_eq!(a.presence_penalty.to_bits(), b.presence_penalty.to_bits());
        assert_eq!(
            a.repetition_penalty.to_bits(),
            b.repetition_penalty.to_bits()
        );
        assert_eq!(a.seed, b.seed);
    }

    #[test]
    fn runtime_build_sha256_is_deterministic_and_nonzero() {
        let first = runtime_build_sha256();
        let second = runtime_build_sha256();
        assert_eq!(first, second);
        assert_ne!(first, [0u8; 32]);
    }

    #[test]
    fn greedy_sampler_roundtrip_via_wire_codec() {
        let params = SamplingParams {
            temperature: 0.0,
            top_p: 1.0,
            top_k: 0,
            min_p: 0.0,
            presence_penalty: 0.0,
            repetition_penalty: 1.0,
            seed: None,
            stop: vec!["<eos>".to_string()],
        };
        let prompt = [10u32, 20, 30];
        let history = TokenHistory::new(false, &prompt);
        let prompt_len = 3u32;

        let wire = sampler_to_wire(&params, None, &history, prompt_len).unwrap();
        assert_eq!(wire.rng_algo, RngAlgo::GreedyNone);
        assert_eq!(wire.rng_state, 0);
        let bytes = encode_sampler_wire(&wire).unwrap();
        let decoded = decode_sampler_wire(&bytes).unwrap();
        assert_eq!(decoded, wire);

        let restored = sampler_from_wire(&decoded).unwrap();
        assert!(restored.rng.is_none());
        assert_params_bitwise_equal(&params, &restored.params);
        assert!(restored.params.stop.is_empty());
        assert!(!restored.history.is_enabled());
        assert_eq!(restored.prompt_len, prompt_len);
    }

    #[test]
    fn seeded_splitmix64_continuation_is_bitwise_identical() {
        let params = SamplingParams {
            temperature: 0.8,
            top_p: 0.9,
            top_k: 16,
            min_p: 0.0,
            presence_penalty: 0.3,
            repetition_penalty: 1.15,
            seed: Some(12345),
            stop: Vec::new(),
        };
        let prompt = [1u32, 2, 3, 4, 5, 6, 7, 8];
        let vocab: usize = 64;

        let logits_for = |step: usize| -> Vec<f32> {
            (0..vocab)
                .map(|i| (((i * 31 + step * 17 + 7) % 97) as f32 * 0.1) - 2.0)
                .collect()
        };

        let mut live_rng = Rng::from_seed(params.seed);
        let mut live_history = TokenHistory::new(true, &prompt);

        for step in 0..5 {
            let token = params.sample(&logits_for(step), vocab, &live_history, &mut live_rng);
            live_history.push(token);
        }

        let wire =
            sampler_to_wire(&params, Some(&live_rng), &live_history, prompt.len() as u32).unwrap();
        let bytes = encode_sampler_wire(&wire).unwrap();
        let decoded = decode_sampler_wire(&bytes).unwrap();
        let restored = sampler_from_wire(&decoded).unwrap();
        assert_params_bitwise_equal(&params, &restored.params);
        assert_eq!(restored.prompt_len, prompt.len() as u32);
        let mut restored_rng = restored.rng.expect("SplitMix64 rng must be restored");
        let mut restored_history = restored.history;
        assert_eq!(restored_rng.raw_state(), live_rng.raw_state());

        let mut live_tokens = Vec::new();
        let mut restored_tokens = Vec::new();
        for step in 5..25 {
            let logits = logits_for(step);
            let live_token = params.sample(&logits, vocab, &live_history, &mut live_rng);
            live_history.push(live_token);
            live_tokens.push(live_token);

            let restored_token =
                restored
                    .params
                    .sample(&logits, vocab, &restored_history, &mut restored_rng);
            restored_history.push(restored_token);
            restored_tokens.push(restored_token);
        }
        assert_eq!(live_tokens, restored_tokens);
        assert_eq!(live_rng.raw_state(), restored_rng.raw_state());
    }

    #[test]
    fn rejects_non_finite_params_overflow_top_k_and_overlapping_history() {
        let base_params = SamplingParams {
            temperature: 0.8,
            top_p: 0.9,
            top_k: 16,
            min_p: 0.0,
            presence_penalty: 0.3,
            repetition_penalty: 1.15,
            seed: Some(12345),
            stop: Vec::new(),
        };
        let history = TokenHistory::new(true, &[1, 2, 3]);

        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            for field in [
                "temperature",
                "top_p",
                "presence_penalty",
                "repetition_penalty",
            ] {
                let mut params = base_params.clone();
                match field {
                    "temperature" => params.temperature = bad,
                    "top_p" => params.top_p = bad,
                    "presence_penalty" => params.presence_penalty = bad,
                    _ => params.repetition_penalty = bad,
                }
                assert!(
                    sampler_to_wire(&params, None, &history, 3).is_err(),
                    "sampler_to_wire accepted {field} = {bad}"
                );
            }
        }

        if cfg!(target_pointer_width = "64") {
            let mut params = base_params.clone();
            params.top_k = u32::MAX as usize + 1;
            assert!(sampler_to_wire(&params, None, &history, 3).is_err());
        }

        let valid_wire = SamplerWire {
            rng_algo: RngAlgo::SplitMix64,
            rng_state: 42,
            initial_seed: Some(12345),
            temperature_bits: 0.8f32.to_bits(),
            top_p_bits: 0.9f32.to_bits(),
            top_k: 16,
            presence_penalty_bits: 0.3f32.to_bits(),
            repetition_penalty_bits: 1.15f32.to_bits(),
            prompt_len: 3,
            history_enabled: true,
            prompt_only_tokens: vec![1, 2],
            generated_tokens: vec![3],
        };
        assert!(sampler_from_wire(&valid_wire).is_ok());

        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            for field in [
                "temperature",
                "top_p",
                "presence_penalty",
                "repetition_penalty",
            ] {
                let mut wire = valid_wire.clone();
                match field {
                    "temperature" => wire.temperature_bits = bad.to_bits(),
                    "top_p" => wire.top_p_bits = bad.to_bits(),
                    "presence_penalty" => wire.presence_penalty_bits = bad.to_bits(),
                    _ => wire.repetition_penalty_bits = bad.to_bits(),
                }
                assert!(
                    sampler_from_wire(&wire).is_err(),
                    "sampler_from_wire accepted {field} = {bad}"
                );
            }
        }

        let overlapping = SamplerWire {
            prompt_only_tokens: vec![1, 2],
            generated_tokens: vec![2, 3],
            ..valid_wire
        };
        assert!(sampler_from_wire(&overlapping).is_err());
    }
}
