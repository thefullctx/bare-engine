# Qwen4-35B-A3B + DFlash2: reference specification for BARE

Phase 0 of the Qwen4 port. This document is the contract between BARE's Qwen4 kernels and
engine (Wave 2) and the reference. It pins the upstream sources, lists every tensor, gives every
op's equation and precision, defines the DFlash2 tap, and states the tolerances that Phase 2
(kernels) and Phase 3 (engine) must meet.

Companion files:

| File | Purpose |
|---|---|
| `scripts/qwen4_oracle.py` | Layer-streaming GPU oracle (target + DFlash2 drafter), fixture writer, HF parity harness |
| `scripts/gen_qwen4_synth.py` | Deterministic synthetic checkpoint (all ops and formats, 0.87 GiB) |
| `fixtures/qwen4_synth/` | Committed regression fixtures from the synthetic checkpoint + HF parity report |
| `fixtures/qwen4/` | Real-checkpoint fixtures, produced by the same script once the weights are intact |

## 1. Pinned upstream sources

| Source | Commit | Files used |
|---|---|---|
| huggingface/transformers | `4d3c8dcf9064055d92f5ff36b6b5e25706cb79c0` | `models/qwen4_exp/{modeling,configuration}_qwen4_exp.py` (modeling sha256 `9ed655aaff545e7d…`), `masking_utils.py`, `cache_utils.py` |
| sgl-project/sglang | `56ef8661eaa594f604cb2a968098a6095edb73aa` | `models/qwen4_exp.py`, `models/qwen3_5.py`, `speculative/dflash_utils.py`, `speculative/dflash_worker_v2.py` |
| sgl-project/sglang (drafter converter) | `c19e9c7d19a873498c4fee1d789596c1a2b6e6f0` | named in `Dflash2/config.json` `specforge_artifact.sglang_commit` |
| DGX Spark SGLang patch (`sunnychase/qwen4-35b-dgx-spark-sglang`, README clones `PicoNVIDIA/qwen4-35b-dgx-spark-sglang`) | `main` @ `51f6321ec7dc86cbaf35205f551f868595abd4ad` | `patches/qwen4_exp.py` (`_prepare_attn_stage` tap capture), `patches/qwen3_5.py` (`set_dflash_layers_to_capture`) |

The HF model code is the numerical reference. SGLang is the reference for DFlash2 integration
(which tensor is tapped, how the drafter is driven). Section 9 explains why the patch above is
needed.

## 2. Configuration

Real checkpoint (`/home/decapostos/Qwen4-35B-A3B/config.json`, `text_config`):

| Field | Value | Notes |
|---|---|---|
| `hidden_size` | 2048 | |
| `hc_count`, `hc_lowrank` | 4, 256 | residual = 4 streams × 2048 = 8192 |
| `num_hidden_layers` | 40 | `layer_types`: `linear_attention` ×3 then `full_attention`, repeated (full at 3, 7, …, 39) |
| GatedDeltaNet | 16 QK heads, 32 V heads, head_dim 128 (k and v), conv k=4 | `output_gate_type` sigmoid |
| Attention | 16 q heads, 2 KV heads, head_dim 256 | q_proj also emits a per-head output gate |
| RoPE | `rope_theta` 1e7, `partial_rotary_factor` 0.25 → 64 rotary dims, NeoX (rotate-half) | M-RoPE `mrope_section` [11,11,10] is the identity for text (all 3 axes = token position) |
| QSA indexer | 4 heads × 128 + 1 key head × 128, `compress_ratio` 4, `budget` 2048 tokens | |
| MoE | 256 experts, top-8, `moe_intermediate` 512, shared expert 512 + sigmoid gate, `norm_topk_prob` True (HF default) | |
| PLE | `ple_layer_ids` [2] (1-indexed → `layers.1`), `ngram_size` 3, 8 heads per n-gram order, `ple_embed_dim` 2048, conv k=4 dilation 3 | |
| PLE vocabulary | `ngram_vocab_size_base` 1e7, padded to a multiple of 512, 128 FP8 shards of 1,250,028 × 128 | 160,003,584 rows, 20.5 GB |
| `vocab_size` | 248,320 | untied `lm_head` |
| `rms_norm_eps` | 1e-6 | |
| EOS | `eos_token_id` 248044 (PLE reset token); generation stops on [248046 `<|im_end|>`, 248044] | |
| Final norm | none: `hyper_connection_mixer` (GatedResidual without combine) produces the final hidden state | |
| Quantization | modelopt `MIXED_PRECISION`: routed experts NVFP4 (W4A4, static input scale); PLE table FP8; everything else BF16 | |

DFlash2 drafter (`Dflash2/config.json`): 5 layers, hidden 2048, 16 q / 2 KV heads × 128, MLP 6144,
`sliding_window` 2048, `block_size` 8, `mask_token_id` 248077, `final_logit_softcapping` null,
`selector_rank` 256 / `selector_top_k` 16, `conv_kernel_size` 2 / `conv_group_size` 16,
no `embed_tokens` (uses the target's), `target_layer_ids` [19, 23, 27, 31, 35].

## 3. Tensor inventory (target)

Prefix `model.language_model.` omitted except where shown. All BF16 unless noted.

| Tensor | Shape | Dtype |
|---|---|---|
| `embed_tokens.weight` | [248320, 2048] | |
| `lm_head.weight` (no prefix) | [248320, 2048] | |
| `hyper_connection_mixer.hc_norm.weight` | [8192] | (1+w) |
| `hyper_connection_mixer.input_mix_weight_down.weight` | [256, 8192] | |
| `hyper_connection_mixer.input_mix_weight_up.weight` | [8192, 256] | |
| `layers.N.{attn,mlp}_hyper_connection.hc_norm.weight` | [8192] | (1+w) |
| `layers.N.{attn,mlp}_hyper_connection.input_mix_weight_down.weight` | [256, 8192] | |
| `layers.N.{attn,mlp}_hyper_connection.input_mix_weight_up.weight` | [8192, 256] | |
| `layers.N.{attn,mlp}_hyper_connection.block_inject_weight.weight` | [4, 8192] | |
| `layers.N.linear_attn.in_proj_qkv.weight` | [8192, 2048] | rows: q 2048 \| k 2048 \| v 4096 |
| `layers.N.linear_attn.in_proj_z.weight` | [4096, 2048] | |
| `layers.N.linear_attn.in_proj_{a,b}.weight` | [32, 2048] | |
| `layers.N.linear_attn.conv1d.weight` | [8192, 1, 4] | depthwise |
| `layers.N.linear_attn.A_log`, `dt_bias` | [32] | BF16 |
| `layers.N.linear_attn.norm.weight` | [128] | plain w |
| `layers.N.linear_attn.out_proj.weight` | [2048, 4096] | |
| `layers.N.self_attn.q_proj.weight` | [8192, 2048] | per head h: rows [512h, 512h+256) = q, [512h+256, 512h+512) = gate |
| `layers.N.self_attn.{k,v}_proj.weight` | [512, 2048] | |
| `layers.N.self_attn.o_proj.weight` | [2048, 4096] | |
| `layers.N.self_attn.{q,k}_norm.weight` | [256] | (1+w) |
| `layers.N.self_attn.indexer.index_qk_proj.weight` | [640, 2048] | rows: 4×128 q \| 128 k |
| `layers.N.self_attn.indexer.{q,k}_layernorm.weight` | [128] | (1+w) |
| `layers.N.mlp.gate.weight` | [256, 2048] | router |
| `layers.N.mlp.shared_expert.{gate,up}_proj.weight` | [512, 2048] | |
| `layers.N.mlp.shared_expert.down_proj.weight` | [2048, 512] | |
| `layers.N.mlp.shared_expert_gate.weight` | [1, 2048] | |
| `layers.N.mlp.experts.E.{gate,up}_proj.weight` | [512, 1024] | U8, packed e2m1 |
| `layers.N.mlp.experts.E.{gate,up}_proj.weight_scale` | [512, 128] | F8_E4M3 (ue4m3) |
| `layers.N.mlp.experts.E.down_proj.weight` | [2048, 256] | U8 |
| `layers.N.mlp.experts.E.down_proj.weight_scale` | [2048, 32] | F8_E4M3 |
| `layers.N.mlp.experts.E.*.weight_scale_2`, `*.input_scale` | [] | F32 |
| `layers.1.ple.key_proj.weight` | [8192, 2048] | |
| `layers.1.ple.value_proj.weight` | [2048, 2048] | |
| `layers.1.ple.norm_{key,query,conv}.weight` | [8192] | (1+w), group 2048 |
| `layers.1.ple.conv1d.weight` | [8192, 1, 4] | depthwise, dilation 3 |
| `layers.1.ple.ple_embedding.ngram_embedding.shard_S.weight` | [1250028, 128] × 128 | F8_E4M3 |
| `layers.1.ple.ple_embedding.ngram_embedding.weight_scale` | [] | F32 (0.0051) |
| `layers.1.ple.ple_embedding.layer_multipliers` | [3] | I64 |
| `layers.1.ple.ple_embedding.ngram_heads_{vocab_sizes,offsets}` | [16] | I64 |

`mtp.*` and `model.visual.*` are not used by the text path. Some layer-0 experts are stored as
all-zero NVFP4 tensors; kernels must handle them, and the synthetic checkpoint includes one
(layer 0, expert 5).

## 4. Forward pass

Notation: `T` tokens, `x` = residual `[T, 8192]` viewed as 4 streams × 2048. Unless stated, a
matmul is `bf16 × bf16 → bf16` with fp32 accumulation (`F.linear`). Element-wise ops run in BF16
unless an fp32 cast is shown.

### 4.1 Embedding
`x = repeat(embed[ids], 4)`: all four streams start as the same embedding row.

### 4.2 The two RMSNorm variants
* **Qwen4ExpTextRMSNorm** (`(1+w)`, optionally grouped): `y = bf16( (xf / sqrt(mean_g(xf²) + eps)) · (1 + w_f32) )`
  with `xf = fp32(x)`. The mean runs over groups of `group` channels. Group = 2048 for every
  8192-wide norm (`hc_norm`, PLE norms), so each stream is normalized independently. For per-head
  norms (`q_norm`, `k_norm`, indexer norms) the group is the head (256 / 128). The weight is
  applied in fp32, before the cast.
* **Qwen4ExpTextRMSNormGated** (plain `w`, DeltaNet output): `n = bf16(xf · rsqrt(mean(xf²)+eps))`;
  `y = bf16( (w · n) · sigmoid(fp32(z)) )`. Here the weight multiplies after the cast to BF16, the
  gate is fp32, and the activation is sigmoid (`output_gate_type`).
* DFlash2 drafter norms are Qwen3 style: `w · bf16(xf · rsqrt(mean(xf²)+eps))`.

### 4.3 4-stream hyper-connections (`Qwen4ExpTextGatedResidual`)
```
normed = RMSNorm_(1+w), group 2048 (x)                                # [T, 8192]
m      = sigmoid( up( silu( down(normed) / 4 ) ) )                    # [T, 8192] → 4 × [T, 2048]
mixed  = mean_over_streams( m ⊙ normed )                              # [T, 2048]  ← block input
inj    = 2 · sigmoid( block_inject(normed) / 4 )                      # [T, 4]
x'     = x + flatten( block_out[:, None, :] · inj[:, :, None] )       # [T, 8192]
```
Each decoder layer applies this twice: `attn_hyper_connection` around attention or DeltaNet, then
`mlp_hyper_connection` around the MoE. The final `hyper_connection_mixer` computes only `mixed`,
which feeds `lm_head` directly (there is no final norm).

### 4.4 PLE: per-layer n-gram embedding (`layers.1`, before its attention mix)
State: a 2-token id history (initialised to `[eos, eos]`) and the last 9 rows of
`norm_conv(gated)`, a [9, 8192] state.
1. `hist = ctx(2) ++ ids`. For shift s ∈ {0,1,2}, `tok_s[t] = hist[t-s]` when `t-s` lies in the same
   EOS-delimited segment, else `eos`. A segment starts right after an `eos`; the `eos` itself ends
   the previous segment.
2. Bigram heads 0..7: `key = tok0·m0 XOR tok1·m1`. Trigram heads 8..15: `key = tok0·m0 XOR tok1·m1 XOR tok2·m2`.
   This is int64 wrap-around arithmetic, with `m` = `layer_multipliers`.
   `row[h] = (key mod vocab_size[h]) + offset[h]` (`torch.remainder`, non-negative).
3. `emb = concat_h bf16( fp8(table[row[h]]) · weight_scale )`, giving [T, 16·128 = 2048].
4. `k = RMSNorm_(1+w),g2048(key_proj(emb))` [T, 4, 2048]; `v = value_proj(emb)` [T, 2048];
   `q = RMSNorm_(1+w),g2048(x)` [T, 4, 2048].
5. `g = Σ_c(k ⊙ q) / sqrt(2048)` per stream; `g = sign(g) · sqrt(max(|g|, 1e-6))` (signed sqrt);
   `gated = sigmoid(g) · v`, giving [T, 4, 2048].
6. `n = RMSNorm_(1+w),g2048(gated)`; `c = silu( depthwise_conv1d(n, k=4, dilation=3, causal) )`.
   Output `t` reads `n[t], n[t-3], n[t-6], n[t-9]`, which is why the state is 9 rows.
7. `x += gated + c`.

### 4.5 Gated DeltaNet (linear-attention layers)
```
qkv = conv_silu( in_proj_qkv(h) )   causal depthwise k=4 over [3-row state ++ new]; state = last 3 rows (pre-conv)
q,k = split 16×128 each, v = 32×128;  z = in_proj_z(h) [T,32,128]
beta = sigmoid(in_proj_b(h));  g = −exp(fp32 A_log) · softplus(fp32 in_proj_a(h) + dt_bias)
q,k  : each QK head serves 2 consecutive V heads (repeat_interleave 2), fp32, L2-normalised (eps 1e-6), q · 128^-0.5
S_t  = exp(g_t) S_{t-1};  S_t += k_t ⊗ beta_t (v_t − S_tᵀ k_t);  o_t = S_tᵀ q_t      (state [32,128,128] fp32)
y    = out_proj( RMSNormGated(o, z) )
```
Prefill, and any multi-token step, uses the chunked form (`chunk_size` 64, UT transform via
`solve_triangular`), seeded with the cached state. Only single-token cached steps use the
recurrent form. That split must hold for bit parity.

### 4.6 QSA attention (full-attention layers)
```
qg   = q_proj(h).view(T,16,512);  q = qg[...,:256], gate = qg[...,256:]   (interleaved per head)
q    = RMSNorm_(1+w)(q) per head;  k = RMSNorm_(1+w)(k_proj(h).view(T,2,256));  v = v_proj(h).view(T,2,256)
q,k  = NeoX RoPE on dims 0..63 (cos/sin computed fp32, cast to bf16), position = absolute token index
```
Indexer:
```
iq, ik = split(index_qk_proj(h), [512, 128]);  iq = RoPE(RMSNorm_(1+w)(iq.view(T,4,128)))
block key b (tokens 4b..4b+3, only when complete): kb = RoPE_at(4b)( RMSNorm_(1+w)( bf16(mean_fp32(ik[4b:4b+4])) ) )
score(t, b) = Σ_heads relu( fp32(iq[t]) · fp32(kb) ) / sqrt(128)
```
Selection for the query at position p:
* complete blocks `C = (p+1) // 4`; blocks `b ≥ C` are masked to −inf;
* top-`min(512, #blocks)` blocks by score (`torch.topk`), expanded to their 4 tokens;
* plus an unconditional tail of tokens `4C .. p` (0..3 tokens) outside the budget;
* so at most 2048 + 3 = **2051** keys are attended.

Attention is eager GQA (KV head j serves q heads 8j..8j+7):
`softmax_fp32( bf16(q kᵀ) · 256^-0.5 + mask ) → bf16`, then `· v`. The mask is 0 for selected keys
and `bf16.min` elsewhere. Then `o = o_proj( attn · sigmoid(gate) )`.

### 4.7 MoE
```
p    = softmax_fp32(router(h));  (w, e) = top8(p);  w = bf16(w / Σw)
out  = Σ_{e ascending} index_add( w · down_e( silu(gate_e(h)) ⊙ up_e(h) ) )
out += sigmoid(shared_expert_gate(h)) · shared_down( silu(shared_gate(h)) ⊙ shared_up(h) )
```
HF evaluates `gate_e` and `up_e` as one fused `[1024, 2048]` GEMM, `gate_up_proj[e] = cat(gate, up)`.
The oracle does the same.

### 4.8 NVFP4 experts
* Weight `W[n, k] = e2m1(code) · ue4m3(weight_scale[n, k/16]) · weight_scale_2`.
* Packing: byte `j` of a row holds element `2j` in the low nibble and `2j+1` in the high nibble.
  Bit 3 of each nibble is the sign, bits 0..2 index {0, .5, 1, 1.5, 2, 3, 4, 6}.
* **W4A16 (oracle mode `bf16`, = HF)**: `y = x_bf16 · bf16(W)ᵀ`.
* **W4A4 (oracle mode `w4a4`)**: each activation group of 16 gets block scale
  `bs = e4m3( min(amax/(6·input_scale), 448) )`, element `q = e2m1_rn(x / (bs·input_scale))` (ties to
  even code), and accumulation is fp32: `y = Σ q·bs·input_scale · W`. Real `input_scale` ≈ 0.0016
  (gate/up) and 0.0075 (down).

### 4.9 Decode state per sequence
* DeltaNet layer (×30): conv [3, 8192] BF16 + recurrent [32, 128, 128] fp32.
* QSA layer (×10): K and V [T, 2, 256] BF16, indexer raw keys [T, 128], block keys [⌊T/4⌋, 128].
  The raw keys are needed only for the incomplete tail block.
* PLE layer: 2 token ids + [9, 8192] BF16.

## 5. Synthetic checkpoint

`python3 -P scripts/gen_qwen4_synth.py --out /tmp/qwen4-synth` (seed 20261208) writes 813 MB of
target weights in 3 files with `model.safetensors.index.json`, plus a 123 MB drafter.
Regeneration is bit-identical: sha256 over all safetensors is `875779fb245a6130…`.

Every per-op dimension and storage format is the real one:

* hidden 2048, 4 streams;
* DeltaNet 16/32 × 128;
* QSA 16/2 × 256 with interleaved gate;
* indexer 4×128;
* RoPE 64/1e7;
* group-2048 norms;
* PLE 16 FP8 heads, k=4 d=3, `ple_layer_ids` [2];
* NVFP4 experts with all four scale tensors, plus one all-zero expert;
* sigmoid shared expert, final mixer, untied `lm_head`;
* 5-tap DFlash2 with fc [2048, 10240].

Reduced to stay under 1 GiB:

| Field | Real | Synthetic |
|---|---|---|
| layers / `layer_types` | 40, (lin×3, full)×10 | 6: lin, lin+PLE, lin, QSA, lin, QSA |
| experts (top-k) | 256 (8) | 16 (8) |
| `vocab_size` | 248,320 | 8,192 |
| eos / DFlash2 mask id | 248044 / 248077 | 8188 / 8189 |
| `ngram_vocab_size_base`, `split_ngram_parts` | 1e7, 128 | 1000, 4 (shards split across two files) |
| `indexer_budget` | 2048 tokens | 64 tokens (16 blocks), so ≤ 67 attended; prompts of 150 / 301 tokens exercise block dropping |
| drafter layers / MLP / window / taps | 5 / 6144 / 2048 / [19,23,27,31,35] | 2 / 1024 / 64 / [1,2,3,4,5] |

## 6. Parity: `qwen4_oracle.py` vs pinned transformers

`flock /tmp/bare-gpu.lock python3 -P scripts/qwen4_oracle.py --model /tmp/qwen4-synth --hf-parity --hf-src <pinned transformers> --out fixtures/qwen4_synth`

**Reference model.** HF `Qwen4ExpForCausalLM` with eager attention and eager experts, BF16.

* Its state dict is the synthetic checkpoint.
* NVFP4 experts are dequantized into HF's fused `[E, 1024, 2048]` / `[E, 2048, 512]` layout.
* The FP8 PLE shards are concatenated and scaled.
* Hooks capture every decoder-layer output and every `attn_hyper_connection` mix output (the
  DFlash2 tap).

**Comparison.** The oracle runs the same token chunks with its own incremental state. HF runs
without a cache for single-shot prefill and with `DynamicCache` for chunked prefill and decode.

| Case | Forward calls | What it covers |
|---|---|---|
| `prefill_t{1,6,13,67,150,301}` | 6 | T mod 4 ∈ {1,2,1,3,2,1} (QSA tail 1..3); eos inside t13/t67/t150/t301, back-to-back eos in t67, eos at position 0 in t301 (PLE reset); repeated 6-gram (t67); 150/301 > budget (block dropping) |
| `chunked_prefill_t150_61+89` | 2 | chunked DeltaNet with initial state, QSA tail carried across chunks |
| `decode_t67_prefill+14x1` | 15 | recurrent DeltaNet, single-token QSA, block completion at every 4th step, PLE history |
| `decode_t301_prefill+21x1` | 22 | decode with > budget blocks |
| `chunked_t150_3+1+1+3+142` | 5 | 1-token and 3-token chunks across a block boundary, then a long chunk |

**Result** (`fixtures/qwen4_synth/hf_parity.json`): **650 of 650 comparisons are bit-exact**.

* That is the logits [T, 8192], all 6 layer outputs [T, 8192] and all 6 attn-mix taps [T, 2048]
  over 50 forward calls.
* `max_abs_diff = 0` everywhere, and argmax agreement is 1.0.
* The reported cosines are ≥ 0.99999982; they are not exactly 1 only because of fp32 rounding in
  the cosine itself.

The HF reference was run from the pinned `modeling_qwen4_exp.py`, `masking_utils.py` and
`cache_utils.py` (plus the pinned modules they import) on top of transformers 5.5.4. The full
repository could not be fetched over the current cellular link.

What HF parity does **not** cover:
* NVFP4 decoding and the W4A4 path. HF consumes dequantized weights, so both are checked
  separately: re-quantizing the dequantized weights reproduces the same codes and scales.
* The DFlash2 drafter, which has no HF implementation; its oracle follows BARE's DFlash2 semantics.

## 7. W4A4 vs W4A16 (synthetic, prefill, all positions)

| Prompt | T | top-1 agree | KL mean | KL max | max \|Δlogit\| |
|---|---|---|---|---|---|
| t6 | 6 | 0.833 | 0.0203 | 0.0288 | 0.90 |
| t13 | 13 | 0.769 | 0.0109 | 0.0170 | 0.78 |
| t67 | 67 | 0.836 | 0.0118 | 0.0399 | 1.04 |
| t150 | 150 | 0.847 | 0.0115 | 0.0424 | 1.12 |
| t301 | 301 | 0.900 | 0.0118 | 0.0356 | 1.01 |

Random synthetic weights give flat next-token distributions, so top-1 agreement here understates
what real weights will show. The real-checkpoint run records the same metrics per prompt in
`fixtures/qwen4/<prompt>.json` (`w4a4_vs_bf16`).

## 8. Tolerances for Phase 2 (kernels) and Phase 3 (engine)

Compare against the oracle mode that matches the kernel's numerics: `bf16` for W4A16, `w4a4` for
W4A4.

**Phase 2: per kernel** (inputs taken from `fixtures/qwen4_synth/ops_t13.safetensors` or
regenerated by the oracle):

| Quantity | Requirement |
|---|---|
| Integer / selection outputs: PLE row ids, router top-8 ids, QSA selected-token set, NVFP4 dequant | bit-exact |
| Norms, hyper-connection mix/combine, RoPE, PLE gate/conv, gated RMSNorm (BF16 out) | cosine ≥ 0.99999 and max abs diff ≤ 2 BF16 ulp of the reference value |
| GEMM-bearing ops with a different accumulation order (fused MMA, split-K) | cosine ≥ 0.9999, max abs diff ≤ 1% of the reference absmax |
| DeltaNet state after prefill / each decode step (fp32) | cosine ≥ 0.9999 |
| QSA attention output | cosine ≥ 0.9999 when the selected set is identical |
| W4A4 expert GEMM vs oracle `w4a4` | cosine ≥ 0.999 |

**Phase 3: end to end** (`fixtures/qwen4_synth/<prompt>.json`, then `fixtures/qwen4/` once real
weights are available):

| Quantity | Requirement |
|---|---|
| Prefill logits, every position | cosine ≥ 0.999 vs oracle; top-1 agreement ≥ 0.98 |
| `prefill_top` / `decode_top` top-64 | ≥ 60/64 id overlap; matching log-probs within 0.05 |
| Greedy continuation (8 synthetic / 64 real tokens) | identical for the first 8 tokens; on real prompts identical until the first position where the oracle's top-2 log-prob gap is < 0.1 |
| Real-weight mean NLL | within 0.02 nats of the oracle mode with the same numerics |
| W4A4 engine vs oracle `bf16` (real weights) | KL mean ≤ 0.02 nats; top-1 agreement ≥ 0.95 (provisional until the real run) |
| DFlash2 taps (`taps_*.safetensors`) | cosine ≥ 0.9999 per tap layer |
| DFlash2 draft logits / selected tokens | cosine ≥ 0.999 / identical tokens given identical taps |
| QSA attended count per query | ≤ budget + 3 (2051 real, 67 synthetic) |

The real-weight thresholds are provisional. Re-baseline them from the first
`fixtures/qwen4/summary.json` run if the oracle's own W4A4-vs-W4A16 spread is wider.

## 9. DFlash2 tap definition

**Default tap.** The default (`--tap-mode attn_hc_mix_input`) is the output of layer L's
`attn_hyper_connection` mix, as described in the DGX Spark SGLang patch.

* It is the `[T, 2048]` BF16 block input that layer L's attention or DeltaNet consumes.
* On `layers.1` it is taken after the PLE add, because PLE runs before the mix.

**Context features.** The drafter's context features are these 5 taps, concatenated in
`target_layer_ids` order, giving [T, 10240]. They pass through `fc` [2048, 10240] and
`hidden_norm`, then each drafter layer's k/v projections, before entering the sliding-window
context KV.

**Why the DGX Spark patch is needed.** Upstream SGLang (both commits above) marks layers for
capture through `set_dflash_layers_to_capture` → `_is_layer_to_capture`. Its Qwen4 decoder never
forwards `captured_last_layer_outputs` to the stage boundary, so upstream Qwen4 + DFlash2 has no
defined tap. The DGX Spark patch fixes this: `Qwen4ExpLayerExtensionMixin._prepare_attn_stage`
calls `captured.capture(hidden_states)` right after
`hidden_states = self.attn_boundary.prepare(hidden_states, forward_batch)`.

**Verification status of the patch.** A partial fetch of the patch repo (commit above) confirmed:
* that `_prepare_attn_stage` capture;
* `getattr(layer, "_is_layer_to_capture", False)` in `Qwen4ExpModel.forward`.

The body of `attn_boundary.prepare`, which is the PLE add followed by
`attn_hyper_connection.mix`, was read from the patch author's description, not verbatim. Neither
the line-numbered ranges nor `set_dflash_layers_to_capture`'s body could be read verbatim over
the current link.

**Which layers.**
* The drafter's own `dflash_config.target_layer_ids` is **[19, 23, 27, 31, 35]**.
  SGLang's `DFlashDraftConfig.resolve_target_layer_ids` returns exactly this list when present.
* **[1, 10, 19, 28, 37]** is `build_target_layer_ids(40, 5)`, the fallback SGLang uses only when a
  drafter config names no layers.

The oracle therefore defaults to the drafter's configured ids and accepts `--tap-layers` to
override them. If the patch's `set_dflash_layers_to_capture` applies an offset or ignores the
config, rerun with the override.

**Candidates measured on real weights.** The real-checkpoint run measures drafter acceptance for
all four tap candidates (`dflash2_tap_candidates`), on both the prompt and the greedy
continuation, and confirms the choice empirically:

| Mode | Tensor at configured layer L |
|---|---|
| `attn_hc_mix_input` (default) | layer L attn mix output (post-PLE) |
| `attn_hc_mix_next` | layer L+1 attn mix output, i.e. SGLang's "capture before layer L+1" (+1 mapping); `hyper_connection_mixer` output for the last layer |
| `stream_mean` | mean of the 4 residual streams after layer L |
| `stream0` | residual stream 0 after layer L |

**Drafter semantics** (oracle `Dflash2Oracle`, written to follow BARE `dflash2.rs`; the two have not yet been compared numerically, which the Wave 2 tests do with `taps_t67_*`):
* The block is `[anchor, mask×7]` at positions `ctx_len..ctx_len+7`. It is embedded with the
  target's `embed_tokens` with no embed norm.
* Each of 5 layers runs:
  1. a dynamic conv (`base_kernel` [2,2,2048] + `kernel_projection` [4·128, 2048] per-group deltas);
  2. GQA 16/2×128 attention over `context KV[max(0, ctx_len−2048) : ctx_len] ++ block KV`
     (RoPE θ 1e7, full head_dim);
  3. a dynamic conv;
  4. the MLP, then a dynamic conv.
* After the final norm, the target `lm_head` produces logits; the top-16 then go through the
  candidate selector (rank-256 predecessor/successor codebooks).

## 10. Fixtures

`fixtures/qwen4_synth/` is produced by `flock /tmp/bare-gpu.lock python3 -P scripts/qwen4_oracle.py --model /tmp/qwen4-synth --out fixtures/qwen4_synth`.
Regenerating gives bit-identical tensors; the JSON differs only in timings.

| File | Contents |
|---|---|
| `t{1,6,13,67,150,301}.json` | prompt ids; for `bf16` and `w4a4`: mean NLL, top-64 log-probs at the last 4 prefill positions, 8 greedy tokens and the top-64 after each incremental decode step; per-layer mean/std/absmax/sha256/slices; QSA attended counts; checksums of all 4 tap candidates; DFlash2 drafts (anchors, selected tokens, head top-1, head top-16 for 2 anchors); W4A4-vs-bf16 metrics |
| `ops_t13.safetensors` | per-op tensors for prompt t13, layers 0 (DeltaNet), 1 (PLE + DeltaNet), 3 (QSA): `x_in`, `attn_in`, `attn_out`, `x_mid`, `mlp_in`, `moe_out`, `x_out`; PLE `ple_ids` [13,16], `ple_emb`, `ple_gate` [13,4], `ple_out`; QSA `qsa_select` [13,13], `qsa_block_keys`; plus `final_hidden`, `logits`, `prompt_ids` |
| `taps_t67_attn_hc_mix_input.safetensors` | `taps` [67, 10240], `ids`, `draft_logits_anchor{16,24,32,40}` [7, 8192] f32 |
| `summary.json`, `hf_parity.json` | run summary; the section 6 parity report |

`fixtures/qwen4/` uses the same layout from the real checkpoint:

* Command: `flock /tmp/bare-gpu.lock python3 -P scripts/qwen4_oracle.py --model /home/decapostos/Qwen4-35B-A3B --out fixtures/qwen4`.
* Prompts: `short` (40 tokens), `medium` (1386), `long` (9040), `thinking` (49) and `tool_call`
  (258), all rendered by the checkpoint's `encoding_qwen4.py`.
* Decode: 64 greedy tokens.
* Per-op tensors: layers 0/1/3 of `short`.
* Tap acceptance: all four candidates.
* Peak GPU memory: designed for under 12 GiB (dense weights resident, experts dequantized per layer); each prompt's `peak_gpu_gib` records the measured value.

Historical note from the initial real-checkpoint oracle capture: that run was blocked on the
shard re-download, because 8 of 11 target shards failed their SHA-256 and contained zero-filled spans.
