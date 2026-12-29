#!/usr/bin/env python3
"""Deterministic synthetic NemoChonk-Nano-95B-A7B-Preview checkpoint generator.

Produces a small but format-faithful checkpoint for CPU parity / unit tests:

  * hybrid_layer_pattern "M-M*EME" (7 sublayers, 4 blocks: M-, M, *E, ME)
  * wide residual (3 streams), Gated DeltaProduct mixers, DSA Sparse-MQA mixers
  * Shortcut-MoE with MXFP4-packed routed experts (E2M1 + UE8M0, group 32)
  * dense squared_relu FFNs, MTP drafter (depth 3, single residual stream)
  * consolidated-00001-of-00001.safetensors + index + params.json + tekken.json

CRITICAL CHECKPOINT QUIRK (matches the real checkpoint on d381): for `E`
(Shortcut-MoE) blocks, `ffn_norm.*` and `ffn_connection.*` live under
`layers.{mixer+1}.*`, but `experts.*`, `gate.weight`, `router_biases`,
`routed_expert_*`, `shared_experts.*`, `shortcut_moe_pre_norm.weight` and
`shortcut_moe_reader.read_logit` live under `layers.{mixer}.*` (the mixer
sublayer). Dense `-` blocks store everything under `layers.{mixer+1}.*`.

Usage:
  python3 scripts/gen_nemochonk_synth.py <out_dir> [--real-dims] [--seed 42]
      [--dsa-topk N] [--vocab-size N]
"""

from __future__ import annotations

import argparse
import base64
import json
import math
import struct
from pathlib import Path

import torch
from safetensors.torch import save_file

E2M1_MAG = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]
PATTERN = "M-M*EME"
NUM_RESIDUALS = 3


def ceil_pow2(x: float) -> float:
    """Smallest power of two >= x (x > 0)."""
    if x <= 0.0:
        return 2.0 ** -20
    m, e = math.frexp(x)  # x = m * 2**e, m in [0.5, 1)
    if m == 0.5:
        return 2.0 ** (e - 1)
    return 2.0 ** e


def make_qscale(weight: torch.Tensor) -> torch.Tensor:
    """F32 [out, in//32] qscale_weight: ceil_pow2(max(|block|)/448), min 2^-20."""
    w = weight.detach().float()
    out, inn = w.shape
    assert inn % 32 == 0, f"qscale needs in % 32 == 0, got {inn}"
    blocks = w.reshape(out, inn // 32, 32)
    amax = blocks.abs().amax(dim=2)
    scales = torch.empty_like(amax)
    for i in range(amax.shape[0]):
        for j in range(amax.shape[1]):
            s = ceil_pow2(float(amax[i, j]) / 448.0)
            scales[i, j] = max(s, 2.0 ** -20)
    return scales


def encode_mxfp4(values: torch.Tensor, gen: torch.Generator) -> tuple[torch.Tensor, torch.Tensor]:
    """Pack float [rows, cols] (cols % 32 == 0) into MXFP4 U8 + UE8M0 scales.

    lo nibble = even column, hi nibble = odd column. Returns
    (packed U8 [rows, cols//2], weight_scale U8 [rows, cols//32]).
    """
    rows, cols = values.shape
    assert cols % 32 == 0
    packed = torch.zeros(rows, cols // 2, dtype=torch.uint8)
    scales = torch.zeros(rows, cols // 32, dtype=torch.uint8)
    v = values.detach().float()
    for r in range(rows):
        for g in range(cols // 32):
            grp = v[r, g * 32:(g + 1) * 32]
            amax = float(grp.abs().max())
            if amax == 0.0:
                scale = 2.0 ** -127
                codes = [0] * 32
            else:
                scale = ceil_pow2(amax / 6.0)
                if scale < 2.0 ** -126:
                    scale = 2.0 ** -127
                codes = []
                for x in grp.tolist():
                    mag = abs(x) / scale
                    best, best_d = 0, float("inf")
                    for idx, m in enumerate(E2M1_MAG):
                        d = abs(mag - m)
                        if d < best_d:
                            best, best_d = idx, d
                    codes.append(best | (8 if x < 0 else 0))
            e = 0 if scale <= 2.0 ** -127 else 127 + int(round(math.log2(scale)))
            scales[r, g] = e
            for j in range(16):
                packed[r, g * 16 + j] = codes[2 * j] | (codes[2 * j + 1] << 4)
    return packed, scales


def randn_bf16(shape, std: float, gen: torch.Generator) -> torch.Tensor:
    return (torch.randn(shape, generator=gen) * std).to(torch.bfloat16)


def norm_bf16(shape, gen: torch.Generator) -> torch.Tensor:
    return (1.0 + 0.1 * torch.randn(shape, generator=gen)).to(torch.bfloat16)


def logit_vec(base: list[float], jitter: float, gen: torch.Generator) -> torch.Tensor:
    """Distinct, non-zero BF16 logit vector of length NUM_RESIDUALS."""
    vals = [b + float(torch.randn((), generator=gen)) * jitter for b in base]
    return torch.tensor(vals, dtype=torch.float32).to(torch.bfloat16)


def blocks_of_pattern(pattern: str) -> list[dict]:
    """Group sublayers into blocks: each M/* starts a block; a following -/E attaches."""
    blocks = []
    for idx, ch in enumerate(pattern):
        if ch in ("M", "*"):
            blocks.append({"mixer": idx, "kind": ch, "ffn": None, "ffn_idx": None})
        elif ch in ("-", "E"):
            assert blocks, f"FFN char {ch!r} at {idx} with no preceding mixer"
            assert blocks[-1]["ffn"] is None, f"duplicate FFN for block {blocks[-1]}"
            blocks[-1]["ffn"] = ch
            blocks[-1]["ffn_idx"] = idx
        else:
            raise ValueError(f"unknown pattern char {ch!r}")
    return blocks


def build_params(real_dims: bool, seed: int, dsa_topk: int | None, vocab_size: int | None) -> dict:
    if real_dims:
        dim, hidden_dim = 256, 512
        n_heads, head_dim = 4, 256
        dsa = {"topk": 8, "n_heads": 4, "head_dim": 128, "rope_head_dim": 0,
               "match_nope": True, "ssmax_scaling": False, "norm_eps": 1e-6,
               "sharing": "off,off,off,full,off,off,off",
               "fp8_indexer": True, "fp8_kv_cache": True}
        gdp = {"n_qk_heads": 2, "n_v_heads": 2, "qk_head_dim": 128, "v_head_dim": 64,
               "conv_kernel_size": 4, "num_householder": 3, "output_gate": "mamba2",
               "decay": {"activation": "softplus", "lower_bound": None}}
        moe = {"num_experts": 16, "num_experts_per_tok": 4, "expert_latent_dim": 128,
               "expert_latent_rms_norm": True, "expert_hidden_dim": 256,
               "num_shared_experts": 1, "routed_scale": 3.16, "shortcut_moe_pos1": True,
               "experts_fake_quant": "mxfp4", "renorm_strategy": "NORMALIZED_SIGMOID",
               "use_load_balancing_bias": True, "router_bias_space": "score"}
    else:
        dim, hidden_dim = 128, 256
        n_heads, head_dim = 4, 64
        dsa = {"topk": 8, "n_heads": 2, "head_dim": 32, "rope_head_dim": 0,
               "match_nope": True, "ssmax_scaling": False, "norm_eps": 1e-6,
               "sharing": "off,off,off,full,off,off,off",
               "fp8_indexer": True, "fp8_kv_cache": True}
        gdp = {"n_qk_heads": 4, "n_v_heads": 4, "qk_head_dim": 32, "v_head_dim": 16,
               "conv_kernel_size": 4, "num_householder": 3, "output_gate": "mamba2",
               "decay": {"activation": "softplus", "lower_bound": None}}
        moe = {"num_experts": 8, "num_experts_per_tok": 2, "expert_latent_dim": 64,
               "expert_latent_rms_norm": True, "expert_hidden_dim": 128,
               "num_shared_experts": 1, "routed_scale": 3.16, "shortcut_moe_pos1": True,
               "experts_fake_quant": "mxfp4", "renorm_strategy": "NORMALIZED_SIGMOID",
               "use_load_balancing_bias": True, "router_bias_space": "score"}
    if dsa_topk is not None:
        dsa["topk"] = dsa_topk
    vocab = vocab_size if vocab_size is not None else 512
    mtp_dsa = dict(dsa)
    mtp_dsa["sharing"] = None
    mtp_dsa["fp8_kv_cache"] = False
    return {
        "dim": dim,
        "hidden_dim": hidden_dim,
        "n_layers": len(PATTERN),
        "vocab_size": vocab,
        "tied_embeddings": False,
        "norm_eps": 1e-5,
        "max_position_embeddings": 1048576,
        "unemb_logits_in_fp32": True,
        "nope": "nope",
        "ffn_type": "squared_relu",
        "squared_relu_tanh_clamp_scale": 16.0,
        "hybrid_layer_pattern": PATTERN,
        "n_heads": n_heads,
        "n_kv_heads": 1,
        "head_dim": head_dim,
        "dsa": dsa,
        "gdp": gdp,
        "moe": moe,
        "residual": {
            "residual_discount": None,
            "wide_residual": {
                "num_residuals": NUM_RESIDUALS,
                "wide_embedding": False,
                "write_init_scale": 0.01,
                "retention": {"init": 0.999, "max_forget": 0.1},
            },
        },
        "mtp": {
            "n_layers": 1,
            "depth": 3,
            "target_activation_layers": "-1",
            "norm_strategy": "megatron",
            "dspark": None,
            "is_moe": True,
            "nope": "nope",
            "shortcut_moe": True,
            "dsa": mtp_dsa,
        },
        "quantization": {
            "quant_method": "mxfp4",
            "routed_experts": "mxfp4",
            "trunk": "bfloat16",
            "fp8_indexer": True,
            "fp8_kv_cache": True,
        },
        "converted": {"PackMxfp4RoutedExperts": True},
    }


def add_connection(tensors: dict, prefix: str, gen: torch.Generator) -> None:
    tensors[f"{prefix}.reader.read_logit"] = logit_vec([-0.5, 0.25, 0.75], 0.05, gen)
    tensors[f"{prefix}.writer.write_logit"] = logit_vec([0.4, -0.3, 0.6], 0.05, gen)
    tensors[f"{prefix}.writer.discount.retention_logit"] = logit_vec([-0.2, 0.5, -0.9], 0.05, gen)


def add_gdp(tensors: dict, prefix: str, p: dict, gen: torch.Generator) -> None:
    dim = p["dim"]
    g = p["gdp"]
    n_qk, n_v = g["n_qk_heads"], g["n_v_heads"]
    qk_d, v_d, H, K = g["qk_head_dim"], g["v_head_dim"], g["num_householder"], g["conv_kernel_size"]
    q_dim, k_dim, v_dim = n_qk * qk_d, n_qk * H * qk_d, n_v * H * v_d
    out_dim = n_v * v_d
    tensors[f"{prefix}.wq.weight"] = randn_bf16((q_dim, dim), 0.07, gen)
    tensors[f"{prefix}.wk.weight"] = randn_bf16((k_dim, dim), 0.07, gen)
    tensors[f"{prefix}.wv.weight"] = randn_bf16((v_dim, dim), 0.07, gen)
    tensors[f"{prefix}.wo_gate.weight"] = randn_bf16((out_dim, dim), 0.07, gen)
    tensors[f"{prefix}.w_decay.weight"] = randn_bf16((n_v, dim), 0.07, gen)
    tensors[f"{prefix}.w_beta.weight"] = randn_bf16((n_v * H, dim), 0.07, gen)
    tensors[f"{prefix}.wo.weight"] = randn_bf16((dim, out_dim), 0.07, gen)
    tensors[f"{prefix}.decay.A_log"] = torch.empty(n_v).uniform_(-1.5, 0.5, generator=gen).to(torch.bfloat16)
    tensors[f"{prefix}.decay.dt_bias"] = torch.empty(n_v).uniform_(-1.0, 1.0, generator=gen).to(torch.bfloat16)
    tensors[f"{prefix}.o_norm.weight"] = norm_bf16((n_v * v_d,), gen)
    tensors[f"{prefix}.q_conv1d.weight"] = randn_bf16((q_dim, K), 0.07, gen)
    tensors[f"{prefix}.k_conv1d.weight"] = randn_bf16((k_dim, K), 0.07, gen)
    tensors[f"{prefix}.v_conv1d.weight"] = randn_bf16((v_dim, K), 0.07, gen)


def add_dsa(tensors: dict, prefix: str, p: dict, dsa_cfg: dict, gen: torch.Generator) -> None:
    dim = p["dim"]
    n_heads, head_dim = p["n_heads"], p["head_dim"]
    wq = randn_bf16((n_heads * head_dim, dim), 0.07, gen)
    wk = randn_bf16((head_dim, dim), 0.07, gen)
    wv = randn_bf16((head_dim, dim), 0.07, gen)
    wo = randn_bf16((dim, n_heads * head_dim), 0.07, gen)
    tensors[f"{prefix}.wq.weight"] = wq
    tensors[f"{prefix}.wq.qscale_weight"] = make_qscale(wq)
    tensors[f"{prefix}.wk.weight"] = wk
    tensors[f"{prefix}.wk.qscale_weight"] = make_qscale(wk)
    tensors[f"{prefix}.wv.weight"] = wv
    tensors[f"{prefix}.wv.qscale_weight"] = make_qscale(wv)
    tensors[f"{prefix}.wo.weight"] = wo
    tensors[f"{prefix}.wo.qscale_weight"] = make_qscale(wo)
    idx = dsa_cfg
    wq_b = randn_bf16((idx["n_heads"] * idx["head_dim"], dim), 0.07, gen)
    tensors[f"{prefix}.indexer.wq_b.weight"] = wq_b
    tensors[f"{prefix}.indexer.wq_b.qscale_weight"] = make_qscale(wq_b)
    tensors[f"{prefix}.indexer.wk.weight"] = randn_bf16((idx["head_dim"], dim), 0.07, gen)
    tensors[f"{prefix}.indexer.weights_proj.weight"] = randn_bf16((idx["n_heads"], dim), 0.07, gen)
    tensors[f"{prefix}.indexer.q_input_norm.weight"] = norm_bf16((dim,), gen)
    tensors[f"{prefix}.indexer.q_input_norm.bias"] = (0.1 * torch.randn(dim, generator=gen)).to(torch.bfloat16)
    tensors[f"{prefix}.indexer.k_norm.weight"] = norm_bf16((idx["head_dim"],), gen)
    tensors[f"{prefix}.indexer.k_norm.bias"] = (0.1 * torch.randn(idx["head_dim"], generator=gen)).to(torch.bfloat16)


def add_dense_ffn(tensors: dict, prefix: str, p: dict, gen: torch.Generator) -> None:
    dim, hidden = p["dim"], p["hidden_dim"]
    w1 = randn_bf16((hidden, dim), 0.07, gen)
    w2 = randn_bf16((dim, hidden), 0.07, gen)
    tensors[f"{prefix}.w1.weight"] = w1
    tensors[f"{prefix}.w1.qscale_weight"] = make_qscale(w1)
    tensors[f"{prefix}.w2.weight"] = w2
    tensors[f"{prefix}.w2.qscale_weight"] = make_qscale(w2)


def add_moe(tensors: dict, prefix: str, p: dict, gen: torch.Generator) -> None:
    """MoE tensors stored under `prefix` (mixer sublayer for E blocks, mtp_layers.0 for MTP)."""
    dim = p["dim"]
    m = p["moe"]
    n_exp, latent, hidden = m["num_experts"], m["expert_latent_dim"], m["expert_hidden_dim"]
    tensors[f"{prefix}.gate.weight"] = randn_bf16((n_exp, dim), 0.05, gen)
    tensors[f"{prefix}.router_biases"] = (0.1 * torch.randn(n_exp, generator=gen)).to(torch.bfloat16)
    tensors[f"{prefix}.routed_expert_down_proj.weight"] = randn_bf16((latent, dim), 0.07, gen)
    tensors[f"{prefix}.routed_expert_up_proj.weight"] = randn_bf16((dim, latent), 0.07, gen)
    tensors[f"{prefix}.routed_expert_norm.weight"] = norm_bf16((latent,), gen)
    tensors[f"{prefix}.shortcut_moe_pre_norm.weight"] = norm_bf16((dim,), gen)
    tensors[f"{prefix}.shortcut_moe_reader.read_logit"] = logit_vec([-0.45, 0.3, 0.7], 0.05, gen)
    for e in range(n_exp):
        w1_raw = torch.randn(hidden, latent, generator=gen) * 0.05
        packed, scale = encode_mxfp4(w1_raw, gen)
        tensors[f"{prefix}.experts.{e}.w1.weight"] = packed
        tensors[f"{prefix}.experts.{e}.w1.weight_scale"] = scale
        w2_raw = torch.randn(latent, hidden, generator=gen) * 0.05
        packed, scale = encode_mxfp4(w2_raw, gen)
        tensors[f"{prefix}.experts.{e}.w2.weight"] = packed
        tensors[f"{prefix}.experts.{e}.w2.weight_scale"] = scale
    sw1 = randn_bf16((hidden, dim), 0.07, gen)
    sw2 = randn_bf16((dim, hidden), 0.07, gen)
    tensors[f"{prefix}.shared_experts.w1.weight"] = sw1
    tensors[f"{prefix}.shared_experts.w1.qscale_weight"] = make_qscale(sw1)
    tensors[f"{prefix}.shared_experts.w2.weight"] = sw2
    tensors[f"{prefix}.shared_experts.w2.qscale_weight"] = make_qscale(sw2)


def build_tensors(p: dict, gen: torch.Generator) -> dict[str, torch.Tensor]:
    dim, vocab = p["dim"], p["vocab_size"]
    tensors: dict[str, torch.Tensor] = {}
    tensors["tok_embeddings.weight"] = randn_bf16((vocab, dim), 0.05, gen)
    tensors["output.weight"] = randn_bf16((vocab, dim), 0.05, gen)
    tensors["norm.weight"] = norm_bf16((dim,), gen)
    tensors["wide_residual_readout.read_logit"] = logit_vec([-0.5, 0.25, 0.75], 0.05, gen)

    for block in blocks_of_pattern(PATTERN):
        mixer, ffn_idx, ffn = block["mixer"], block["ffn_idx"], block["ffn"]
        mp = f"layers.{mixer}"
        add_connection(tensors, f"{mp}.attention_connection", gen)
        tensors[f"{mp}.attention_norm.weight"] = norm_bf16((dim,), gen)
        if block["kind"] == "M":
            add_gdp(tensors, f"{mp}.attention", p, gen)
        else:
            add_dsa(tensors, f"{mp}.attention", p, p["dsa"], gen)
        if ffn == "-":
            fp = f"layers.{ffn_idx}"
            tensors[f"{fp}.ffn_norm.weight"] = norm_bf16((dim,), gen)
            add_connection(tensors, f"{fp}.ffn_connection", gen)
            add_dense_ffn(tensors, f"{fp}.ffn.ffn", p, gen)
        elif ffn == "E":
            # Verified on d381: for E blocks ALL FFN-side tensors (ffn_norm,
            # ffn_connection, experts, gate, router_biases, routed_expert_*,
            # shared_experts, shortcut_moe_*) live under the MIXER sublayer `mp`.
            tensors[f"{mp}.ffn_norm.weight"] = norm_bf16((dim,), gen)
            add_connection(tensors, f"{mp}.ffn_connection", gen)
            add_moe(tensors, mp, p, gen)

    # MTP drafter: single residual stream, no connections / shortcut reader.
    mtp = p["mtp"]
    tensors["mtp_norm_e.weight"] = norm_bf16((dim,), gen)
    tensors["mtp_norm_h.weight"] = norm_bf16((dim,), gen)
    tensors["mtp_norm.weight"] = norm_bf16((dim,), gen)
    ml = randn_bf16((dim, 2 * dim), 0.07, gen)
    tensors["mtp_linear.weight"] = ml
    tensors["mtp_linear.qscale_weight"] = make_qscale(ml)
    mp0 = "mtp_layers.0"
    tensors[f"{mp0}.attention_norm.weight"] = norm_bf16((dim,), gen)
    tensors[f"{mp0}.ffn_norm.weight"] = norm_bf16((dim,), gen)
    add_dsa(tensors, f"{mp0}.attention", p, mtp["dsa"], gen)
    add_moe(tensors, mp0, p, gen)
    # add_moe also wrote shortcut_moe_reader.read_logit; MTP has no reader.
    tensors.pop(f"{mp0}.shortcut_moe_reader.read_logit", None)
    return tensors


SPECIAL_TOKENS = {
    0: "<unk>", 1: "<s>", 2: "</s>", 3: "[INST]", 4: "[/INST]",
    5: "[AVAILABLE_TOOLS]", 6: "[/AVAILABLE_TOOLS]", 7: "[TOOL_RESULTS]",
    8: "[/TOOL_RESULTS]", 9: "[TOOL_CALLS]", 10: "[IMG]", 11: "<pad>",
    12: "[IMG_BREAK]", 13: "[IMG_END]", 17: "[SYSTEM_PROMPT]",
    18: "[/SYSTEM_PROMPT]", 32: "[ARGS]", 33: "[CALL_ID]", 34: "[THINK]",
    35: "[/THINK]", 36: "[MODEL_SETTINGS]", 37: "[/MODEL_SETTINGS]",
}


def build_tekken(vocab_size: int) -> dict:
    num_special = 100
    special = []
    for i in range(num_special):
        special.append({"rank": i, "token_str": SPECIAL_TOKENS.get(i, f"<SPECIAL_{i}>"),
                        "is_control": i not in (34, 35)})
    num_regular = vocab_size - num_special
    vocab = []
    for r in range(num_regular):
        if r < 256:
            token_str = chr(r)
            token_bytes = base64.b64encode(bytes([r])).decode()
        else:
            token_str = f"tok_{r}"
            token_bytes = base64.b64encode(token_str.encode()).decode()
        vocab.append({"rank": r, "token_bytes": token_bytes, "token_str": token_str})
    return {
        "config": {
            "pattern": r"(?s:\S+)",
            "num_vocab_tokens": vocab_size,
            "default_vocab_size": vocab_size,
            "default_num_special_tokens": num_special,
            "version": "v15",
        },
        "special_tokens": special,
        "vocab": vocab,
        "model_settings_builder": {
            "reasoning_effort": {"enum": ["low", "high", "max"], "accepts_none": True,
                                 "default": "high"},
        },
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Generate a synthetic NemoChonk checkpoint.")
    ap.add_argument("out_dir")
    ap.add_argument("--real-dims", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--dsa-topk", type=int, default=None)
    ap.add_argument("--vocab-size", type=int, default=None)
    args = ap.parse_args()

    gen = torch.Generator().manual_seed(args.seed)
    params = build_params(args.real_dims, args.seed, args.dsa_topk, args.vocab_size)
    tensors = build_tensors(params, gen)

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    shard = "consolidated-00001-of-00001.safetensors"
    save_file({k: v.contiguous() for k, v in tensors.items()}, str(out / shard),
              metadata={"format": "pt"})
    total = sum(v.numel() * v.element_size() for v in tensors.values())
    index = {"metadata": {"total_size": total},
             "weight_map": {k: shard for k in tensors}}
    (out / "consolidated.safetensors.index.json").write_text(json.dumps(index, indent=2))
    (out / "params.json").write_text(json.dumps(params, indent=2))
    (out / "tekken.json").write_text(json.dumps(build_tekken(params["vocab_size"]), indent=2))
    print(f"wrote {len(tensors)} tensors ({total / 1e6:.1f} MB) to {out}")


if __name__ == "__main__":
    main()
