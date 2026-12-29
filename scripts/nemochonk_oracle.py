#!/usr/bin/env python3
"""Pure-PyTorch reference oracle for NemoChonk-Nano-95B-A7B-Preview.

Implements every equation from the NemoChonk spec faithfully (FP32
accumulators, BF16 rounding points as specified) and works on BOTH synthetic
checkpoints (scripts/gen_nemochonk_synth.py) and real 95B checkpoints via
`consolidated.safetensors.index.json` + lazy `safetensors.safe_open` shard
loading. No vLLM dependency.

Checkpoint quirk handled: for `E` (Shortcut-MoE) blocks, `ffn_norm.*` and
`ffn_connection.*` live under `layers.{mixer+1}.*`, while `experts.*`,
`gate.weight`, `router_biases`, `routed_expert_*`, `shared_experts.*`,
`shortcut_moe_pre_norm.weight` and `shortcut_moe_reader.read_logit` live
under `layers.{mixer}.*`. Lookups try the real layout first and fall back to
the other sublayer.

Usage:
  python3 scripts/nemochonk_oracle.py <model_dir> --tokens 1,10,20,30
      [--steps 4] [--mtp] [--fp8-trunk] [--dump-layers] [--full-logits]
      [--self-test] [--stream-layers] [--out json_path] [--device cpu|cuda]
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import struct
from pathlib import Path

import torch
from safetensors import safe_open

E2M1_MAG = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])
BF16 = torch.bfloat16
F32 = torch.float32


# --------------------------------------------------------------------------- helpers

def _up_pow2_f32(scale: torch.Tensor) -> torch.Tensor:
    """Round a non-negative f32 scale UP to the next power of two."""
    bits = scale.view(torch.int32)
    bits = (bits + 0x7FFFFF) & 0x7F800000
    return bits.view(F32)


def _quantize_fp8_grouped(x: torch.Tensor, group_size: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize f32 [n] into e4m3fn groups of `group_size` with upward-pow2 scales."""
    n = x.numel()
    g = max(1, n // group_size)
    gs = n // g  # actual group size (== group_size when divisible, else n)
    xr = x.reshape(g, gs)
    amax = xr.abs().amax(dim=1)
    scale = _up_pow2_f32(amax / 448.0)
    qscale = torch.where(scale == 0.0, torch.zeros_like(scale), 1.0 / scale)
    q = torch.clamp(xr * qscale.unsqueeze(1), -448.0, 448.0).to(torch.float8_e4m3fn)
    return q.reshape(n), scale


def _dequantize_fp8_grouped(q: torch.Tensor, scales: torch.Tensor, group_size: int) -> torch.Tensor:
    n = q.numel()
    g = scales.numel()
    gs = n // g
    return (q.reshape(g, gs).float() * scales.unsqueeze(1)).reshape(n)


def _quantize_fp8_single(x: torch.Tensor) -> tuple[torch.Tensor, float]:
    q, scales = _quantize_fp8_grouped(x, x.numel())
    return q, float(scales[0])


def _ue8m0_decode(e: torch.Tensor) -> torch.Tensor:
    """UE8M0 byte -> f32 scale: e==0 -> 2^-127, else f32_from_bits(e << 23)."""
    bits = (e.to(torch.int32) << 23)
    out = bits.view(F32)
    return torch.where(e == 0, torch.full_like(out, 2.0 ** -127), out)


def dequant_mxfp4(packed: torch.Tensor, scale_bytes: torch.Tensor) -> torch.Tensor:
    """Dequantize MXFP4 U8 [rows, cols//2] + UE8M0 [rows, cols//32] -> f32 [rows, cols]."""
    rows, half = packed.shape
    cols = half * 2
    lo = (packed & 0x0F).to(torch.int64)
    hi = ((packed >> 4) & 0x0F).to(torch.int64)
    codes = torch.stack([lo, hi], dim=2).reshape(rows, cols)  # even col = lo
    mag = E2M1_MAG.to(packed.device)[codes & 7]
    vals = torch.where((codes >> 3) & 1 == 1, -mag, mag)
    scales = _ue8m0_decode(scale_bytes)  # [rows, cols//32]
    return vals * scales.repeat_interleave(32, dim=1)


def rmsnorm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    """RMSNorm over last dim, FP32 accumulate, BF16 out."""
    xf = x.float()
    out = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps) * weight.float()
    return out.to(BF16)


def layernorm(x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor, eps: float) -> torch.Tensor:
    xf = x.float()
    mean = xf.mean(dim=-1, keepdim=True)
    var = xf.pow(2).mean(dim=-1, keepdim=True) - mean.pow(2)
    out = (xf - mean) * torch.rsqrt(var + eps) * weight.float() + bias.float()
    return out.to(BF16)


def linear(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """w [out, in] @ x [in] in FP32, BF16 out."""
    return (w.float() @ x.float()).to(BF16)


def clamped_relu2(x: torch.Tensor, scale: float = 16.0) -> torch.Tensor:
    c = (scale * torch.tanh(x.float() / scale)).to(BF16)
    r = torch.clamp(c.float(), min=0.0)
    return (r * r).to(BF16)


def softplus(x: torch.Tensor) -> torch.Tensor:
    return torch.where(x <= 20.0, torch.log1p(torch.exp(x)), x)


def silu(x: torch.Tensor) -> torch.Tensor:
    return x / (1.0 + torch.exp(-x))


def topk_tiebreak(scores: torch.Tensor, k: int) -> list[int]:
    """Indices of top-k by score, lowest index wins ties."""
    order = sorted(range(scores.numel()), key=lambda i: (-float(scores[i]), i))
    return order[:k]


def blocks_of_pattern(pattern: str) -> list[dict]:
    blocks = []
    for idx, ch in enumerate(pattern):
        if ch in ("M", "*"):
            blocks.append({"mixer": idx, "kind": ch, "ffn": None, "ffn_idx": None})
        elif ch in ("-", "E"):
            assert blocks and blocks[-1]["ffn"] is None, f"bad pattern at {idx}"
            blocks[-1]["ffn"] = ch
            blocks[-1]["ffn_idx"] = idx
        else:
            raise ValueError(f"unknown pattern char {ch!r}")
    return blocks


# --------------------------------------------------------------------------- checkpoint

class Checkpoint:
    def __init__(self, model_dir: str, device: str, fp8_trunk: bool):
        self.dir = Path(model_dir)
        self.device = torch.device(device)
        self.fp8_trunk = fp8_trunk
        self.params = json.loads((self.dir / "params.json").read_text())
        index = json.loads((self.dir / "consolidated.safetensors.index.json").read_text())
        self.weight_map: dict[str, str] = index["weight_map"]
        self._handles: dict[str, object] = {}
        self._cache: dict[str, torch.Tensor] = {}

    def _handle(self, shard: str):
        if shard not in self._handles:
            self._handles[shard] = safe_open(str(self.dir / shard), framework="pt")
        return self._handles[shard]

    def has(self, name: str) -> bool:
        return name in self.weight_map

    def get(self, name: str) -> torch.Tensor:
        if name in self._cache:
            return self._cache[name]
        shard = self.weight_map[name]
        t = self._handle(shard).get_slice(name)[:].to(self.device)
        self._cache[name] = t
        return t

    def get_weight(self, name: str) -> torch.Tensor:
        """Raw weight, or FP8-trunk dequantized f32 weight when --fp8-trunk."""
        if self.fp8_trunk and name.endswith(".weight"):
            qname = name[: -len(".weight")] + ".qscale_weight"
            if self.has(qname):
                key = f"__fp8::{name}"
                if key in self._cache:
                    return self._cache[key]
                w = self.get(name).float()
                scales = self.get(qname).float()
                out, inn = w.shape
                g = inn // 32
                e8m0 = ((scales.view(torch.int32) >> 23) & 0xFF).to(torch.uint8)
                deq_scales = _ue8m0_decode(e8m0)
                q = torch.clamp(w.reshape(out, g, 32) / deq_scales.unsqueeze(-1),
                                -448.0, 448.0).to(torch.float8_e4m3fn)
                deq = (q.float() * deq_scales.unsqueeze(-1)).reshape(out, inn)
                self._cache[key] = deq
                return deq
        return self.get(name)

    def try_get(self, candidates: list[str]) -> torch.Tensor:
        for c in candidates:
            if self.has(c):
                return self.get(c)
        raise KeyError(f"none of {candidates} present in checkpoint")

    def try_get_weight(self, candidates: list[str]) -> torch.Tensor:
        for c in candidates:
            if self.has(c):
                return self.get_weight(c)
        raise KeyError(f"none of {candidates} present in checkpoint")

    def evict(self, prefix: str) -> None:
        for k in [k for k in self._cache if k.startswith(prefix)]:
            del self._cache[k]
        gc.collect()


# --------------------------------------------------------------------------- model

class Model:
    def __init__(self, ckpt: Checkpoint):
        self.ck = ckpt
        self.p = ckpt.params
        self.dim = self.p["dim"]
        self.eps = self.p["norm_eps"]
        self.max_forget = self.p["residual"]["wide_residual"]["retention"]["max_forget"]
        self.blocks = blocks_of_pattern(self.p["hybrid_layer_pattern"])
        self.gdp_state: dict[int, dict] = {}
        self.dsa_state: dict[int, dict] = {}
        self.mtp_dsa_state: dict = {"kv": [], "idx": []}
        self._emb = self.ck.get("tok_embeddings.weight")
        self._out = self.ck.get("output.weight")
        self._norm_w = self.ck.get("norm.weight")
        self._readout_logit = self.ck.get("wide_residual_readout.read_logit")

    # -- wide residual -------------------------------------------------------
    def read_norm(self, streams: torch.Tensor, read_logit: torch.Tensor,
                  norm_w: torch.Tensor) -> torch.Tensor:
        factors = torch.sigmoid(read_logit.float()).to(BF16).float()
        mix = (factors.unsqueeze(1) * streams.float()).sum(dim=0)
        x = mix.to(BF16).float()
        var = (x * x).sum() / self.dim
        return (x * torch.rsqrt(var + self.eps) * norm_w.float()).to(BF16)

    def write(self, streams: torch.Tensor, update: torch.Tensor,
              write_logit: torch.Tensor, retention_logit: torch.Tensor) -> torch.Tensor:
        w = 2.0 * torch.sigmoid(write_logit.float())
        ret = 1.0 - self.max_forget * torch.sigmoid(-retention_logit.float())
        return (streams.float() * ret.unsqueeze(1) + update.float() * w.unsqueeze(1)).to(BF16)

    def _conn(self, prefix: str, kind: str) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return (self.ck.get(f"{prefix}.reader.read_logit"),
                self.ck.get(f"{prefix}.writer.write_logit"),
                self.ck.get(f"{prefix}.writer.discount.retention_logit"))

    # -- GDP -----------------------------------------------------------------
    def _gdp(self, mixer_in: torch.Tensor, prefix: str, state: dict) -> torch.Tensor:
        g = self.p["gdp"]
        n_qk, n_v = g["n_qk_heads"], g["n_v_heads"]
        qk_d, v_d, H, K = g["qk_head_dim"], g["v_head_dim"], g["num_householder"], g["conv_kernel_size"]
        q_dim, k_dim, v_dim = n_qk * qk_d, n_qk * H * qk_d, n_v * H * v_d
        q = linear(mixer_in, self.ck.get_weight(f"{prefix}.wq.weight"))
        k = linear(mixer_in, self.ck.get_weight(f"{prefix}.wk.weight"))
        v = linear(mixer_in, self.ck.get_weight(f"{prefix}.wv.weight"))
        gate = linear(mixer_in, self.ck.get_weight(f"{prefix}.wo_gate.weight"))
        decay = linear(mixer_in, self.ck.get_weight(f"{prefix}.w_decay.weight"))
        beta_logits = linear(mixer_in, self.ck.get_weight(f"{prefix}.w_beta.weight"))
        conv_w = torch.cat([self.ck.get(f"{prefix}.q_conv1d.weight").float(),
                            self.ck.get(f"{prefix}.k_conv1d.weight").float(),
                            self.ck.get(f"{prefix}.v_conv1d.weight").float()], dim=0)
        raw = torch.cat([q.float(), k.float(), v.float()], dim=0)
        cs = state["conv"]
        s = (cs * conv_w[:, :K - 1]).sum(dim=1) + conv_w[:, K - 1] * raw
        state["conv"] = torch.cat([cs[:, 1:], raw.unsqueeze(1)], dim=1)
        y = silu(s).to(BF16)
        qh = y[:q_dim].reshape(n_qk, qk_d)
        kh = y[q_dim:q_dim + k_dim].reshape(n_qk, H, qk_d)
        vh = y[q_dim + k_dim:].reshape(n_v, H, v_d)
        beta = torch.sigmoid(beta_logits.float().reshape(n_v, H))
        A_log = self.ck.get(f"{prefix}.decay.A_log").float()
        dt_bias = self.ck.get(f"{prefix}.decay.dt_bias").float()
        gvec = -torch.exp(A_log) * softplus(decay.float() + dt_bias)
        S = state["S"]
        outs = []
        for h in range(n_v):
            q_h = (qh[h].float() / torch.sqrt((qh[h].float() ** 2).sum() + 1e-6)) * (qk_d ** -0.5)
            for r in range(H):
                if r == 0:
                    S[h] *= torch.exp(gvec[h])
                k_r = kh[h, r].float() / torch.sqrt((kh[h, r].float() ** 2).sum() + 1e-6)
                delta = (vh[h, r].float() - S[h] @ k_r) * beta[h, r]
                S[h] += torch.outer(delta, k_r)
            outs.append(S[h] @ q_h)
        o_norm = self.ck.get(f"{prefix}.o_norm.weight").float().reshape(n_v, v_d)
        gate_h = gate.float().reshape(n_v, v_d)
        y_out = []
        for h in range(n_v):
            z = outs[h] * silu(gate_h[h])
            y_out.append((z * torch.rsqrt(z.pow(2).mean() + self.eps) * o_norm[h]).to(BF16))
        return linear(torch.cat(y_out), self.ck.get_weight(f"{prefix}.wo.weight"))

    # -- DSA -----------------------------------------------------------------
    def _dsa(self, mixer_in: torch.Tensor, prefix: str, dsa_cfg: dict,
             state: dict, fp8_kv: bool) -> torch.Tensor:
        n_heads, head_dim = self.p["n_heads"], self.p["head_dim"]
        scale = head_dim ** -0.5
        q = linear(mixer_in, self.ck.get_weight(f"{prefix}.wq.weight")).reshape(n_heads, head_dim)
        k = linear(mixer_in, self.ck.get_weight(f"{prefix}.wk.weight"))
        v = linear(mixer_in, self.ck.get_weight(f"{prefix}.wv.weight"))
        # KV cache append
        if fp8_kv:
            gs = 128 if head_dim >= 128 else head_dim
            kq, ks = _quantize_fp8_grouped(k.float(), gs)
            vq, vs = _quantize_fp8_grouped(v.float(), gs)
            state["kv"].append((kq, vq, ks, vs))
        else:
            state["kv"].append((k, v))
        # Indexer
        idx = dsa_cfg
        in_h, in_d = idx["n_heads"], idx["head_dim"]
        q_in = layernorm(mixer_in, self.ck.get(f"{prefix}.indexer.q_input_norm.weight"),
                         self.ck.get(f"{prefix}.indexer.q_input_norm.bias"), idx["norm_eps"])
        iq = linear(q_in, self.ck.get_weight(f"{prefix}.indexer.wq_b.weight")).reshape(in_h, in_d)
        ik = layernorm(linear(mixer_in, self.ck.get(f"{prefix}.indexer.wk.weight")),
                       self.ck.get(f"{prefix}.indexer.k_norm.weight"),
                       self.ck.get(f"{prefix}.indexer.k_norm.bias"), idx["norm_eps"])
        iw = linear(mixer_in, self.ck.get(f"{prefix}.indexer.weights_proj.weight")).float() \
            * (in_d ** -0.5 * in_h ** -0.5)
        ik_q, k_scale = _quantize_fp8_single(ik.float())
        state["idx"].append((ik_q, k_scale))
        iq_q = torch.stack([_quantize_fp8_single(iq[h].float())[0] for h in range(in_h)])
        q_scales = torch.tensor([_quantize_fp8_single(iq[h].float())[1] for h in range(in_h)],
                                device=self.ck.device)
        w_eff = iw * q_scales
        t = len(state["kv"]) - 1
        topk = idx["topk"]
        if t + 1 <= topk:
            selected = list(range(t + 1))
        else:
            ik_stack = torch.stack([e[0] for e in state["idx"]])  # [t+1, in_d]
            dots = iq_q.float() @ ik_stack.float().T  # [in_h, t+1]
            scores = (w_eff.unsqueeze(1) * torch.clamp(dots, min=0.0)).sum(dim=0)
            scores = scores * torch.tensor([e[1] for e in state["idx"]], device=self.ck.device)
            selected = sorted(topk_tiebreak(scores, topk))
        outs = []
        for h in range(n_heads):
            sc = []
            for j in selected:
                entry = state["kv"][j]
                if fp8_kv:
                    kd = _dequantize_fp8_grouped(entry[0], entry[2], 128 if head_dim >= 128 else head_dim)
                    vd = _dequantize_fp8_grouped(entry[1], entry[3], 128 if head_dim >= 128 else head_dim)
                else:
                    kd, vd = entry[0].float(), entry[1].float()
                sc.append((q[h].float() @ kd) * scale)
            probs = torch.softmax(torch.stack(sc), dim=0)
            acc = torch.zeros(head_dim, device=self.ck.device)
            for pi, j in zip(probs.tolist(), selected):
                entry = state["kv"][j]
                if fp8_kv:
                    vd = _dequantize_fp8_grouped(entry[1], entry[3], 128 if head_dim >= 128 else head_dim)
                else:
                    vd = entry[1].float()
                acc += pi * vd
            outs.append(acc.to(BF16))
        return linear(torch.cat(outs), self.ck.get_weight(f"{prefix}.wo.weight"))

    # -- FFN / MoE -----------------------------------------------------------
    def _dense_ffn(self, ffn_in: torch.Tensor, prefix: str) -> torch.Tensor:
        h = clamped_relu2(linear(ffn_in, self.ck.get_weight(f"{prefix}.w1.weight")))
        return linear(h, self.ck.get_weight(f"{prefix}.w2.weight"))

    def _moe(self, shortcut_in: torch.Tensor, ffn_in: torch.Tensor,
             mixer_prefix: str, ffn_prefix: str) -> torch.Tensor:
        m = self.p["moe"]
        k = m["num_experts_per_tok"]
        gate = self.ck.try_get_weight([f"{mixer_prefix}.gate.weight", f"{ffn_prefix}.gate.weight"])
        router_logits = gate.float() @ shortcut_in.float()
        scores = torch.sigmoid(router_logits)
        biases = self.ck.try_get([f"{mixer_prefix}.router_biases", f"{ffn_prefix}.router_biases"])
        keys = scores + biases.float()
        ids = topk_tiebreak(keys, k)
        w = torch.tensor([float(scores[i]) for i in ids], device=self.ck.device)
        w = (w / w.sum()) * m["routed_scale"]
        down = self.ck.try_get_weight([f"{mixer_prefix}.routed_expert_down_proj.weight",
                                       f"{ffn_prefix}.routed_expert_down_proj.weight"])
        latent_in = linear(shortcut_in, down)
        latent_out = torch.zeros(m["expert_latent_dim"], device=self.ck.device)
        for wi, eid in zip(w.tolist(), ids):
            w1p = self.ck.try_get([f"{mixer_prefix}.experts.{eid}.w1.weight",
                                   f"{ffn_prefix}.experts.{eid}.w1.weight"])
            w1s = self.ck.try_get([f"{mixer_prefix}.experts.{eid}.w1.weight_scale",
                                   f"{ffn_prefix}.experts.{eid}.w1.weight_scale"])
            w2p = self.ck.try_get([f"{mixer_prefix}.experts.{eid}.w2.weight",
                                   f"{ffn_prefix}.experts.{eid}.w2.weight"])
            w2s = self.ck.try_get([f"{mixer_prefix}.experts.{eid}.w2.weight_scale",
                                   f"{ffn_prefix}.experts.{eid}.w2.weight_scale"])
            h = clamped_relu2(linear(latent_in, dequant_mxfp4(w1p, w1s)))
            latent_out = latent_out + wi * linear(h, dequant_mxfp4(w2p, w2s)).float()
        norm_w = self.ck.try_get([f"{mixer_prefix}.routed_expert_norm.weight",
                                  f"{ffn_prefix}.routed_expert_norm.weight"])
        routed = linear(rmsnorm(latent_out.to(BF16), norm_w, self.eps),
                        self.ck.try_get_weight([f"{mixer_prefix}.routed_expert_up_proj.weight",
                                                f"{ffn_prefix}.routed_expert_up_proj.weight"]))
        sw1 = self.ck.try_get_weight([f"{mixer_prefix}.shared_experts.w1.weight",
                                      f"{ffn_prefix}.shared_experts.w1.weight"])
        sw2 = self.ck.try_get_weight([f"{mixer_prefix}.shared_experts.w2.weight",
                                      f"{ffn_prefix}.shared_experts.w2.weight"])
        shared = linear(clamped_relu2(linear(ffn_in, sw1)), sw2)
        return (routed.float() + shared.float()).to(BF16)

    # -- one target token ----------------------------------------------------
    def run_token(self, token_id: int, stream: bool) -> tuple[torch.Tensor, torch.Tensor, dict]:
        streams = self._emb[token_id].unsqueeze(0).repeat(self.p["residual"]["wide_residual"]["num_residuals"], 1)
        stats: dict[int, dict] = {}
        for bi, block in enumerate(self.blocks):
            mixer, ffn_idx, ffn = block["mixer"], block["ffn_idx"], block["ffn"]
            mp = f"layers.{mixer}"
            r_logit, w_logit, ret_logit = self._conn(f"{mp}.attention_connection", "attn")
            mixer_in = self.read_norm(streams, self.ck.get(f"{mp}.attention_connection.reader.read_logit"),
                                      self.ck.get(f"{mp}.attention_norm.weight"))
            shortcut_in = None
            if ffn == "E":
                shortcut_in = self.read_norm(
                    streams,
                    self.ck.try_get([f"{mp}.shortcut_moe_reader.read_logit",
                                     f"layers.{ffn_idx}.shortcut_moe_reader.read_logit"]),
                    self.ck.try_get([f"{mp}.shortcut_moe_pre_norm.weight",
                                     f"layers.{ffn_idx}.shortcut_moe_pre_norm.weight"]))
            if block["kind"] == "M":
                if mixer not in self.gdp_state:
                    g = self.p["gdp"]
                    self.gdp_state[mixer] = {
                        "conv": torch.zeros(g["n_qk_heads"] * g["qk_head_dim"]
                                            + g["n_qk_heads"] * g["num_householder"] * g["qk_head_dim"]
                                            + g["n_v_heads"] * g["num_householder"] * g["v_head_dim"],
                                            g["conv_kernel_size"] - 1, device=self.ck.device),
                        "S": torch.zeros(g["n_v_heads"], g["v_head_dim"], g["qk_head_dim"],
                                         device=self.ck.device),
                    }
                mixer_out = self._gdp(mixer_in, f"{mp}.attention", self.gdp_state[mixer])
            else:
                if mixer not in self.dsa_state:
                    self.dsa_state[mixer] = {"kv": [], "idx": []}
                mixer_out = self._dsa(mixer_in, f"{mp}.attention", self.p["dsa"],
                                      self.dsa_state[mixer], self.p["dsa"]["fp8_kv_cache"])
            streams = self.write(streams, mixer_out, w_logit, ret_logit)
            last_out = mixer_out
            if ffn is not None:
                fp = f"layers.{ffn_idx}"
                fbase = mp if (ffn == "E" and f"{mp}.ffn_norm.weight" in self.ck.weight_map) else fp
                ffn_in = self.read_norm(streams, self.ck.get(f"{fbase}.ffn_connection.reader.read_logit"),
                                        self.ck.get(f"{fbase}.ffn_norm.weight"))
                if ffn == "-":
                    ffn_out = self._dense_ffn(ffn_in, f"{fp}.ffn.ffn")
                else:
                    ffn_out = self._moe(shortcut_in, ffn_in, mp, fbase)
                fr, fw, fret = self._conn(f"{fbase}.ffn_connection", "ffn")
                streams = self.write(streams, ffn_out, fw, fret)
                last_out = ffn_out
            stats[bi] = {"norm": float(last_out.float().norm()),
                         "sample": [float(x) for x in last_out.float().flatten()[:4].tolist()]}
            if stream:
                self.ck.evict(f"layers.{mixer}.")
                if ffn_idx is not None:
                    self.ck.evict(f"layers.{ffn_idx}.")
        h = self.read_norm(streams, self._readout_logit, self._norm_w)
        logits = self._out.float() @ h.float()
        return logits, h, stats

    # -- MTP -----------------------------------------------------------------
    def run_mtp(self, last_token: int, h_prev: torch.Tensor, stream: bool) -> list[dict]:
        mtp = self.p["mtp"]
        dsa_cfg = mtp["dsa"]
        results = []
        tok = last_token
        for _ in range(mtp["depth"]):
            e = rmsnorm(self._emb[tok], self.ck.get("mtp_norm_e.weight"), self.eps)
            h_n = rmsnorm(h_prev, self.ck.get("mtp_norm_h.weight"), self.eps)
            x = linear(torch.cat([e, h_n]), self.ck.get_weight("mtp_linear.weight"))
            residual = x
            mp0 = "mtp_layers.0"
            shortcut_in = rmsnorm(residual, self.ck.get(f"{mp0}.shortcut_moe_pre_norm.weight"), self.eps)
            attn_in = rmsnorm(x, self.ck.get(f"{mp0}.attention_norm.weight"), self.eps)
            attn_out = self._dsa(attn_in, f"{mp0}.attention", dsa_cfg,
                                 self.mtp_dsa_state, dsa_cfg["fp8_kv_cache"])
            residual = (residual.float() + attn_out.float()).to(BF16)
            ffn_in = rmsnorm(residual, self.ck.get(f"{mp0}.ffn_norm.weight"), self.eps)
            ffn_out = self._moe(shortcut_in, ffn_in, mp0, mp0)
            residual = (residual.float() + ffn_out.float()).to(BF16)
            h_next = rmsnorm(residual, self.ck.get("mtp_norm.weight"), self.eps)
            logits = self._out.float() @ h_next.float()
            results.append({"logits": logits, "token": int(torch.argmax(logits))})
            tok = results[-1]["token"]
            h_prev = h_next
        if stream:
            self.ck.evict("mtp_layers.")
            self.ck.evict("mtp_")
        return results


# --------------------------------------------------------------------------- output helpers

def top_list(logits: torch.Tensor, n: int) -> list[dict]:
    vals, idx = torch.topk(logits, min(n, logits.numel()))
    return [{"token": int(i), "logit": float(v)} for v, i in zip(vals.tolist(), idx.tolist())]


def main() -> None:
    ap = argparse.ArgumentParser(description="NemoChonk pure-PyTorch reference oracle.")
    ap.add_argument("model_dir")
    ap.add_argument("--tokens", required=True, help="comma-separated prompt token ids")
    ap.add_argument("--steps", type=int, default=4)
    ap.add_argument("--mtp", action="store_true")
    ap.add_argument("--fp8-trunk", action="store_true")
    ap.add_argument("--dump-layers", action="store_true")
    ap.add_argument("--full-logits", action="store_true")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--stream-layers", action="store_true")
    ap.add_argument("--out", default=None)
    ap.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    args = ap.parse_args()

    tokens = [int(t) for t in args.tokens.split(",") if t.strip() != ""]
    ck = Checkpoint(args.model_dir, args.device, args.fp8_trunk)
    model = Model(ck)
    vocab = model.p["vocab_size"]
    assert all(0 <= t < vocab for t in tokens), "prompt token out of vocab range"

    logits = h = None
    last_stats = {}
    for tok in tokens:
        logits, h, last_stats = model.run_token(tok, args.stream_layers)
    prefill_h = h  # MTP drafts from the target's post-norm hidden state (step 0)

    out: dict = {"prompt_tokens": tokens, "prefill_top20": top_list(logits, 20)}
    if args.full_logits:
        out["prefill_logits"] = [float(x) for x in logits.tolist()]

    generated: list[int] = []
    step_top10: list[list[dict]] = []
    for _ in range(args.steps):
        step_top10.append(top_list(logits, 10))
        nxt = int(torch.argmax(logits))
        generated.append(nxt)
        logits, h, last_stats = model.run_token(nxt, args.stream_layers)
    out["generated_tokens"] = generated
    out["step_top10"] = step_top10

    if args.mtp:
        drafts = model.run_mtp(tokens[-1], prefill_h, args.stream_layers)
        out["mtp_draft_tokens"] = [d["token"] for d in drafts]
        out["mtp_logits_top10"] = [top_list(d["logits"], 10) for d in drafts]
        if args.full_logits:
            out["mtp_logits"] = [[float(x) for x in d["logits"].tolist()] for d in drafts]

    if args.dump_layers:
        out["layer_norms"] = [last_stats[i]["norm"] for i in sorted(last_stats)]
        out["layer_samples"] = [last_stats[i]["sample"] for i in sorted(last_stats)]

    if args.self_test:
        ok = True
        if not torch.isfinite(logits).all():
            ok = False
        if len(out["prefill_top20"]) != min(20, vocab):
            ok = False
        if any(out["prefill_top20"][i]["logit"] < out["prefill_top20"][i + 1]["logit"]
               for i in range(len(out["prefill_top20"]) - 1)):
            ok = False
        if len(generated) != args.steps or any(not (0 <= t < vocab) for t in generated):
            ok = False
        if args.mtp and (len(out["mtp_draft_tokens"]) != model.p["mtp"]["depth"]
                         or any(not (0 <= t < vocab) for t in out["mtp_draft_tokens"])):
            ok = False
        if args.dump_layers and any(not math.isfinite(n) for n in out["layer_norms"]):
            ok = False
        out["self_test"] = bool(ok)
        if not ok:
            raise SystemExit("self-test FAILED")

    text = json.dumps(out, indent=2)
    if args.out:
        Path(args.out).write_text(text)
        print(f"wrote {args.out}")
    else:
        print(text)


if __name__ == "__main__":
    main()
