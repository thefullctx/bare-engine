//! Standalone CPU reference for NemoChonk-Nano-95B-A7B-Preview.
//!
//! This is the oracle that GPU kernels are compared with, so it favours exact,
//! readable arithmetic over speed. It shares no code with the GPU engine.
//!
//! Numeric conventions:
//! - Every module output (projection, norm, activation, residual stream) is
//!   rounded to BF16, held here as an `f32` with a BF16 value. Router logits,
//!   gates, the recurrent state, softmax and LM-head logits stay FP32.
//! - The model definition fixes no summation order for dot products, means and
//!   softmax sums. They accumulate in `f64` and round once to FP32, so results do
//!   not depend on lane count, thread count or batch size.
//! - Where the spec is silent about rounding, this follows vLLM's `mistral5`
//!   implementation: the residual write is `fma(update, write, stream * retention)`,
//!   the routed and shared outputs enter it as an FP32 sum, and the MTP block norms
//!   read the unrounded FP32 `residual + update`.
//! - Where the spec and vLLM round differently, this follows the spec. `clamped_relu2`
//!   rounds the clamped value to BF16 before squaring (vLLM squares it in FP32), and
//!   every RMSNorm rounds once, after the weight (vLLM's plain RMSNorm also rounds
//!   before it).
//! - `fp8_trunk` quantizes weights only. Activations stay BF16.

use std::cmp::Ordering;
use std::collections::{BTreeSet, HashMap};
use std::path::Path;

use serde_json::Value;

use crate::safetensors::{DType, SafetensorsArchive, TensorView};

const FP8_MAX: f32 = 448.0;
const KV_GROUP: usize = 128;
const MX_BLOCK: usize = 32;
const QK_NORM_EPS: f32 = 1e-6;
/// Tokens evaluated together, layer by layer. Bounds scratch memory only.
const PREFILL_CHUNK: usize = 256;
/// Multiply-adds below which threads cost more than they save.
const PARALLEL_MIN_WORK: usize = 1 << 18;

// ---------------------------------------------------------------------------
// Number formats
// ---------------------------------------------------------------------------

/// Rounds to the nearest BF16 value, ties to even.
pub fn bf16_round(x: f32) -> f32 {
    if x.is_nan() {
        return f32::from_bits(0x7FC0_0000);
    }
    let bits = x.to_bits();
    f32::from_bits((bits + 0x7FFF + ((bits >> 16) & 1)) & 0xFFFF_0000)
}

fn bf16_from_bytes(b: [u8; 2]) -> f32 {
    f32::from_bits((u16::from_le_bytes(b) as u32) << 16)
}

/// Decodes FP8 E4M3FN: bias 7, no infinities, `0x7F` and `0xFF` are NaN.
pub fn e4m3fn_to_f32(bits: u8) -> f32 {
    let exponent = (bits >> 3) & 0xF;
    let mantissa = (bits & 7) as f32;
    let magnitude = match (exponent, bits & 7) {
        (0xF, 7) => f32::NAN,
        (0, _) => mantissa / 512.0,
        _ => (1.0 + mantissa / 8.0) * 2f32.powi(exponent as i32 - 7),
    };
    if bits & 0x80 != 0 {
        -magnitude
    } else {
        magnitude
    }
}

/// Encodes FP8 E4M3FN with round-to-nearest-even, as PyTorch's `float8_e4m3fn`.
///
/// It does not saturate: values that round past 448 become NaN. Quantizers clamp
/// to +-448 first.
pub fn f32_to_e4m3fn(x: f32) -> u8 {
    let sign = ((x.to_bits() >> 24) & 0x80) as u8;
    let magnitude = x.abs();
    // 464 is halfway between 448 and the NaN code, and ties to 448.
    if magnitude.is_nan() || magnitude > 464.0 {
        return sign | 0x7F;
    }
    if magnitude < 2f32.powi(-6) {
        // Subnormals are multiples of 2^-9. A result of 8 is the first normal.
        return sign | (magnitude * 512.0).round_ties_even() as u8;
    }
    let bits = magnitude.to_bits();
    let rounded = (bits + 0x7_FFFF + ((bits >> 20) & 1)) >> 20;
    // Rebias the exponent from 127 to 7.
    sign | (rounded - (120 << 3)) as u8
}

/// Rounds a non-negative value up to a power of two by its bits; zero stays zero.
pub fn ceil_pow2_f32(x: f32) -> f32 {
    f32::from_bits(x.to_bits().wrapping_add(0x7F_FFFF) & 0x7F80_0000)
}

/// Decodes a UE8M0 scale byte.
pub fn ue8m0_to_f32(e: u8) -> f32 {
    if e == 0 {
        2f32.powi(-127)
    } else {
        f32::from_bits((e as u32) << 23)
    }
}

/// Dequantizes one row of OCP MXFP4: E2M1 values, low nibble first, with one
/// UE8M0 scale per 32 columns.
pub fn dequant_mxfp4_row(packed: &[u8], scales: &[u8], out: &mut [f32]) {
    const E2M1: [f32; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];
    assert_eq!(out.len(), packed.len() * 2, "MXFP4 row width");
    assert_eq!(
        out.len().div_ceil(MX_BLOCK),
        scales.len(),
        "MXFP4 scale count"
    );
    for (block, (values, &e)) in out.chunks_mut(MX_BLOCK).zip(scales).enumerate() {
        let scale = ue8m0_to_f32(e);
        for (i, value) in values.iter_mut().enumerate() {
            let col = block * MX_BLOCK + i;
            let nibble = (packed[col / 2] >> (4 * (col % 2))) & 0xF;
            let magnitude = E2M1[(nibble & 7) as usize] * scale;
            *value = if nibble & 8 != 0 {
                -magnitude
            } else {
                magnitude
            };
        }
    }
}

/// Quantizes to E4M3 with one upward power-of-two scale, which it returns.
fn quant_fp8_group(x: &[f32], out: &mut [u8]) -> f32 {
    assert_eq!(x.len(), out.len(), "FP8 group width");
    let amax = x.iter().fold(0.0f32, |m, v| m.max(v.abs()));
    let scale = ceil_pow2_f32(amax / FP8_MAX);
    let inverse = if scale == 0.0 { 0.0 } else { 1.0 / scale };
    for (q, &v) in out.iter_mut().zip(x) {
        *q = f32_to_e4m3fn((v * inverse).clamp(-FP8_MAX, FP8_MAX));
    }
    scale
}

/// Quantizes one indexer query head or key and returns its power-of-two scale.
pub fn quant_indexer_vec(x: &[f32], out_fp8: &mut [u8]) -> f32 {
    quant_fp8_group(x, out_fp8)
}

/// Scale groups per key or value: one per 128 elements, or one for a small head.
fn kv_groups(head_dim: usize) -> usize {
    assert!(
        head_dim > 0 && (head_dim < KV_GROUP || head_dim.is_multiple_of(KV_GROUP)),
        "FP8 KV needs a head size below 128 or a multiple of it, got {head_dim}"
    );
    head_dim.div_ceil(KV_GROUP)
}

fn fp8_kv_row_bytes(head_dim: usize) -> usize {
    2 * head_dim + 8 * kv_groups(head_dim)
}

/// Writes one `fp8_ds_mla` row: `[K e4m3 | V e4m3 | K scales f32 | V scales f32]`.
pub fn quant_fp8_kv_row(k: &[f32], v: &[f32], out_row: &mut [u8]) {
    let head_dim = k.len();
    assert_eq!(v.len(), head_dim, "K and V widths");
    assert_eq!(
        out_row.len(),
        fp8_kv_row_bytes(head_dim),
        "FP8 KV row bytes"
    );
    let (values, scales) = out_row.split_at_mut(2 * head_dim);
    let mut scales = scales.as_chunks_mut::<4>().0.iter_mut();
    for (x, q) in [k, v].into_iter().zip(values.chunks_exact_mut(head_dim)) {
        for (x, q) in x.chunks(KV_GROUP).zip(q.chunks_mut(KV_GROUP)) {
            let scale = quant_fp8_group(x, q);
            *scales.next().expect("one scale per group") = scale.to_le_bytes();
        }
    }
}

/// Reads a row written by [`quant_fp8_kv_row`].
pub fn dequant_fp8_kv_row(row: &[u8], k_out: &mut [f32], v_out: &mut [f32]) {
    let head_dim = k_out.len();
    assert_eq!(v_out.len(), head_dim, "K and V widths");
    assert_eq!(row.len(), fp8_kv_row_bytes(head_dim), "FP8 KV row bytes");
    let (values, scales) = row.split_at(2 * head_dim);
    let mut scales = scales.as_chunks::<4>().0.iter();
    for (x, q) in [k_out, v_out]
        .into_iter()
        .zip(values.chunks_exact(head_dim))
    {
        for (x, q) in x.chunks_mut(KV_GROUP).zip(q.chunks(KV_GROUP)) {
            let scale = f32::from_le_bytes(*scales.next().expect("one scale per group"));
            for (x, &q) in x.iter_mut().zip(q) {
                *x = e4m3fn_to_f32(q) * scale;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Scalar and vector math
// ---------------------------------------------------------------------------

/// `max(0, bf16(scale * tanh(x / scale)))^2`, rounded to BF16.
pub fn clamped_relu2(x: f32, scale: f32) -> f32 {
    let clamped = bf16_round(scale * (x / scale).tanh());
    // Not `f32::max`, which would turn NaN into zero.
    let r = if clamped < 0.0 { 0.0 } else { clamped };
    bf16_round(r * r)
}

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

fn softplus(x: f32) -> f32 {
    if x <= 20.0 {
        (1.0 + x.exp()).ln()
    } else {
        x
    }
}

fn rsqrt(x: f32) -> f32 {
    (1.0 / (x as f64).sqrt()) as f32
}

fn dot(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    let mut lanes = [0f64; 8];
    let ((a8, a_tail), (b8, b_tail)) = (a.as_chunks::<8>(), b.as_chunks::<8>());
    let tail: f64 = a_tail
        .iter()
        .zip(b_tail)
        .map(|(&x, &y)| x as f64 * y as f64)
        .sum();
    for (x, y) in a8.iter().zip(b8) {
        for i in 0..8 {
            lanes[i] += x[i] as f64 * y[i] as f64;
        }
    }
    (lanes.iter().sum::<f64>() + tail) as f32
}

fn rms_norm(x: &[f32], weight: &[f32], eps: f32) -> Vec<f32> {
    assert_eq!(x.len(), weight.len(), "RMSNorm width");
    let r = rsqrt(dot(x, x) / x.len() as f32 + eps);
    x.iter()
        .zip(weight)
        .map(|(&x, &w)| bf16_round(x * r * w))
        .collect()
}

fn layer_norm(x: &[f32], weight: &[f32], bias: &[f32], eps: f32) -> Vec<f32> {
    let n = x.len() as f32;
    let mean = x.iter().map(|&v| v as f64).sum::<f64>() as f32 / n;
    let centered: Vec<f32> = x.iter().map(|&v| v - mean).collect();
    let r = rsqrt(dot(&centered, &centered) / n + eps);
    centered
        .iter()
        .zip(weight.iter().zip(bias))
        .map(|(&c, (&w, &b))| bf16_round(c * r * w + b))
        .collect()
}

/// Indices of the `k` largest keys, best first. The lowest index wins ties.
fn top_k(keys: &[f32], k: usize) -> Vec<usize> {
    // NaN sorts as +inf, as in the official router kernel.
    let key = |i: usize| {
        if keys[i].is_nan() {
            f32::INFINITY
        } else {
            keys[i]
        }
    };
    let mut order: Vec<usize> = (0..keys.len()).collect();
    order.sort_unstable_by(|&a, &b| {
        key(b)
            .partial_cmp(&key(a))
            .unwrap_or(Ordering::Equal)
            .then(a.cmp(&b))
    });
    order.truncate(k);
    order
}

fn argmax(x: &[f32]) -> u32 {
    let mut best = 0;
    for (i, &v) in x.iter().enumerate() {
        if v > x[best] {
            best = i;
        }
    }
    best as u32
}

/// Runs `f(row, output)` for each `width`-wide row of `out`, on threads when the
/// total `work` in multiply-adds pays for them.
fn for_each_row(out: &mut [f32], width: usize, work: usize, f: impl Fn(usize, &mut [f32]) + Sync) {
    let rows = out.len() / width;
    let threads = if work < PARALLEL_MIN_WORK {
        1
    } else {
        std::thread::available_parallelism()
            .map_or(1, |n| n.get())
            .min(rows)
    };
    if threads <= 1 {
        out.chunks_exact_mut(width)
            .enumerate()
            .for_each(|(i, row)| f(i, row));
        return;
    }
    let per_thread = rows.div_ceil(threads);
    std::thread::scope(|scope| {
        for (t, part) in out.chunks_mut(per_thread * width).enumerate() {
            let f = &f;
            scope.spawn(move || {
                for (i, row) in part.chunks_exact_mut(width).enumerate() {
                    f(t * per_thread + i, row);
                }
            });
        }
    });
}

// ---------------------------------------------------------------------------
// Configuration
// ---------------------------------------------------------------------------

fn field<'a>(v: &'a Value, path: &str) -> Result<&'a Value, String> {
    path.split('.')
        .try_fold(v, |v, key| v.get(key))
        .filter(|v| !v.is_null())
        .ok_or_else(|| format!("params.json: missing '{path}'"))
}

fn int(v: &Value, path: &str) -> Result<usize, String> {
    match field(v, path)?.as_u64() {
        Some(n) if n > 0 => Ok(n as usize),
        _ => Err(format!("params.json: '{path}' must be a positive integer")),
    }
}

fn float(v: &Value, path: &str) -> Result<f32, String> {
    let n = field(v, path)?.as_f64();
    n.map(|n| n as f32)
        .ok_or_else(|| format!("params.json: '{path}' must be a number"))
}

fn flag(v: &Value, path: &str, default: bool) -> Result<bool, String> {
    match field(v, path) {
        Err(_) => Ok(default),
        Ok(b) => b
            .as_bool()
            .ok_or_else(|| format!("params.json: '{path}' must be a boolean")),
    }
}

/// Rejects a setting this reference does not implement.
fn require_str(v: &Value, path: &str, expected: &str) -> Result<(), String> {
    match field(v, path)?.as_str() {
        Some(s) if s == expected => Ok(()),
        _ => Err(format!("params.json: '{path}' must be \"{expected}\"")),
    }
}

#[derive(Debug, Clone)]
struct DsaConfig {
    topk: usize,
    index_heads: usize,
    index_dim: usize,
    index_eps: f32,
    fp8_kv: bool,
}

impl DsaConfig {
    fn parse(dsa: &Value) -> Result<Self, String> {
        if !flag(dsa, "fp8_indexer", true)? {
            return Err("params.json: only an FP8 indexer is supported".into());
        }
        for floor in [
            "fp8_indexer_k_amax_floor",
            "fp8_indexer_q_amax_floor",
            "fp8_kv_cache_scale_floor",
        ] {
            if field(dsa, floor).is_ok_and(|v| v.as_f64() != Some(0.0)) {
                return Err(format!(
                    "params.json: nonzero dsa '{floor}' is not supported"
                ));
            }
        }
        Ok(Self {
            topk: int(dsa, "topk")?,
            index_heads: int(dsa, "n_heads")?,
            index_dim: int(dsa, "head_dim")?,
            index_eps: float(dsa, "norm_eps")?,
            fp8_kv: flag(dsa, "fp8_kv_cache", true)?,
        })
    }
}

#[derive(Debug, Clone)]
struct GdpConfig {
    heads: usize,
    k_dim: usize,
    v_dim: usize,
    conv: usize,
    householder: usize,
}

#[derive(Debug, Clone)]
struct MoeConfig {
    experts: usize,
    topk: usize,
    hidden: usize,
    latent: usize,
    shared_hidden: usize,
    scale: f32,
}

#[derive(Debug, Clone)]
struct Config {
    dim: usize,
    vocab: usize,
    eps: f32,
    heads: usize,
    head_dim: usize,
    dense_hidden: usize,
    streams: usize,
    max_forget: f32,
    clamp: f32,
    pattern: Vec<u8>,
    gdp: GdpConfig,
    dsa: DsaConfig,
    moe: MoeConfig,
    mtp_dsa: Option<DsaConfig>,
}

impl Config {
    fn parse(p: &Value) -> Result<Self, String> {
        require_str(p, "ffn_type", "squared_relu")?;
        require_str(p, "nope", "nope")?;
        require_str(p, "moe.router_bias_space", "score")?;
        if int(p, "n_kv_heads")? != 1 {
            return Err("params.json: only one KV head is supported".into());
        }
        if flag(p, "residual.wide_residual.wide_embedding", false)? {
            return Err("params.json: wide_embedding is not supported".into());
        }
        if field(p, "gdp.decay.lower_bound").is_ok() {
            return Err("params.json: gdp.decay.lower_bound is not supported".into());
        }
        if !flag(p, "moe.shortcut_moe_pos1", false)? {
            return Err("params.json: only shortcut MoE is supported".into());
        }
        let gdp = GdpConfig {
            heads: int(p, "gdp.n_qk_heads")?,
            k_dim: int(p, "gdp.qk_head_dim")?,
            v_dim: int(p, "gdp.v_head_dim")?,
            conv: int(p, "gdp.conv_kernel_size")?,
            householder: int(p, "gdp.num_householder")?,
        };
        if int(p, "gdp.n_v_heads")? != gdp.heads {
            return Err("params.json: gdp.n_v_heads must equal gdp.n_qk_heads".into());
        }
        let hidden = int(p, "moe.expert_hidden_dim")?;
        let moe = MoeConfig {
            experts: int(p, "moe.num_experts")?,
            topk: int(p, "moe.num_experts_per_tok")?,
            hidden,
            latent: int(p, "moe.expert_latent_dim")?,
            shared_hidden: hidden * int(p, "moe.num_shared_experts")?,
            scale: float(p, "moe.routed_scale")?,
        };
        if moe.topk > moe.experts {
            return Err("params.json: num_experts_per_tok exceeds num_experts".into());
        }
        let mtp_dsa = match field(p, "mtp") {
            Err(_) => None,
            Ok(mtp) => {
                require_str(mtp, "norm_strategy", "megatron")?;
                if int(mtp, "n_layers")? != 1
                    || !flag(mtp, "is_moe", false)?
                    || !flag(mtp, "shortcut_moe", false)?
                {
                    return Err("params.json: mtp must be one shortcut-MoE layer".into());
                }
                Some(DsaConfig::parse(field(mtp, "dsa")?)?)
            }
        };
        let pattern = field(p, "hybrid_layer_pattern")?
            .as_str()
            .ok_or("params.json: 'hybrid_layer_pattern' must be a string")?
            .as_bytes()
            .to_vec();
        if pattern.len() != int(p, "n_layers")? {
            return Err("params.json: hybrid_layer_pattern length differs from n_layers".into());
        }
        let head_dim = int(p, "head_dim")?;
        if head_dim > KV_GROUP && !head_dim.is_multiple_of(KV_GROUP) {
            return Err(format!("params.json: unsupported head_dim {head_dim}"));
        }
        Ok(Self {
            dim: int(p, "dim")?,
            vocab: int(p, "vocab_size")?,
            eps: float(p, "norm_eps")?,
            heads: int(p, "n_heads")?,
            head_dim,
            dense_hidden: int(p, "hidden_dim")?,
            streams: int(p, "residual.wide_residual.num_residuals")?,
            max_forget: float(p, "residual.wide_residual.retention.max_forget")?,
            clamp: float(p, "squared_relu_tanh_clamp_scale")?,
            pattern,
            gdp,
            dsa: DsaConfig::parse(field(p, "dsa")?)?,
            moe,
            mtp_dsa,
        })
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum FfnKind {
    None,
    Dense,
    Moe,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct BlockSpec {
    /// Sublayer index of the mixer. The FFN, if any, is the next sublayer.
    mixer: usize,
    gdp: bool,
    ffn: FfnKind,
}

fn parse_pattern(pattern: &[u8]) -> Result<Vec<BlockSpec>, String> {
    let mut blocks: Vec<BlockSpec> = Vec::new();
    for (i, &c) in pattern.iter().enumerate() {
        match (c, blocks.last_mut()) {
            (b'M' | b'*', _) => blocks.push(BlockSpec {
                mixer: i,
                gdp: c == b'M',
                ffn: FfnKind::None,
            }),
            (b'-' | b'E', Some(block)) if block.ffn == FfnKind::None => {
                block.ffn = if c == b'E' {
                    FfnKind::Moe
                } else {
                    FfnKind::Dense
                };
            }
            _ => {
                return Err(format!(
                    "hybrid_layer_pattern: unexpected '{}' at sublayer {i}",
                    c as char
                ))
            }
        }
    }
    if blocks.is_empty() {
        return Err("hybrid_layer_pattern is empty".into());
    }
    Ok(blocks)
}

// ---------------------------------------------------------------------------
// Weights
// ---------------------------------------------------------------------------

/// Where a tensor's bytes are: archive number and byte range in that file.
#[derive(Debug, Clone)]
struct Span {
    archive: usize,
    start: usize,
    len: usize,
}

/// The mapped checkpoint shards.
struct Store {
    archives: Vec<SafetensorsArchive>,
    by_name: HashMap<String, usize>,
}

impl Store {
    fn open(dir: &Path) -> Result<Self, String> {
        let index = dir.join("consolidated.safetensors.index.json");
        let files: Vec<String> = if index.is_file() {
            let index = read_json(&index)?;
            let map = field(&index, "weight_map")?
                .as_object()
                .ok_or("weight_map: not an object")?;
            let files: BTreeSet<&str> = map.values().filter_map(Value::as_str).collect();
            files.into_iter().map(String::from).collect()
        } else {
            vec!["consolidated.safetensors".into()]
        };
        let mut store = Self {
            archives: Vec::new(),
            by_name: HashMap::new(),
        };
        for file in files {
            let archive = SafetensorsArchive::open(dir.join(&file))?;
            for name in archive.names() {
                if store
                    .by_name
                    .insert(name.to_string(), store.archives.len())
                    .is_some()
                {
                    return Err(format!("tensor '{name}' is in more than one shard"));
                }
            }
            store.archives.push(archive);
        }
        Ok(store)
    }

    fn get(&self, name: &str) -> Result<(usize, TensorView<'_>), String> {
        let &archive = self
            .by_name
            .get(name)
            .ok_or_else(|| format!("missing tensor '{name}'"))?;
        Ok((archive, self.archives[archive].get(name)?))
    }

    fn span(&self, name: &str, dtype: DType, shape: &[usize]) -> Result<Span, String> {
        let (archive, view) = self.get(name)?;
        view.expect_dtype(dtype)?;
        view.expect_shape(shape)?;
        let start = self.archives[archive].tensor_file_offset(&view) as usize;
        Ok(Span {
            archive,
            start,
            len: view.byte_len(),
        })
    }

    fn bytes(&self, span: &Span) -> &[u8] {
        &self.archives[span.archive].raw_file_slice()[span.start..span.start + span.len]
    }

    /// Reads a small BF16 or FP32 tensor.
    fn floats(&self, name: &str, shape: &[usize]) -> Result<Vec<f32>, String> {
        let (_, view) = self.get(name)?;
        view.expect_shape(shape)?;
        match view.meta.dtype {
            DType::BF16 => Ok(view
                .data
                .as_chunks()
                .0
                .iter()
                .copied()
                .map(bf16_from_bytes)
                .collect()),
            DType::F32 => Ok(f32s_from_bytes(view.data)),
            other => Err(format!(
                "tensor '{name}': expected BF16 or F32, got {other:?}"
            )),
        }
    }
}

fn f32s_from_bytes(bytes: &[u8]) -> Vec<f32> {
    bytes
        .as_chunks()
        .0
        .iter()
        .map(|&b| f32::from_le_bytes(b))
        .collect()
}

fn read_json(path: &Path) -> Result<Value, String> {
    let text = std::fs::read_to_string(path)
        .map_err(|e| format!("failed to read {}: {e}", path.display()))?;
    serde_json::from_str(&text).map_err(|e| format!("invalid JSON in {}: {e}", path.display()))
}

#[derive(Debug, Clone)]
enum Format {
    Bf16,
    /// BF16 weights, fake-quantized to E4M3 with these FP32 block-32 scales.
    Fp8(Span),
    /// BF16 weights, fake-quantized to E4M3 with dynamic UE8M0 block-32 scales.
    Fp8Dynamic,
    /// MXFP4 weights with these UE8M0 block-32 scales.
    Mxfp4(Span),
}

fn mxfp8_dynamic_scale(amax: f32) -> f32 {
    let bits = (amax / FP8_MAX).to_bits();
    let mant = bits & 0x007F_FFFF;
    let exp = (bits >> 23) & 0xFF;
    let round_up = u32::from(mant != 0 && (exp != 0 || mant > 0x0040_0000));
    let e = (exp + round_up).min(254);
    if e == 0 {
        f32::from_bits(0x0040_0000)
    } else {
        f32::from_bits(e << 23)
    }
}

/// A weight matrix, decoded from the mapped file one row at a time.
#[derive(Debug, Clone)]
struct Matrix {
    data: Span,
    format: Format,
    rows: usize,
    cols: usize,
}

impl Matrix {
    fn row(&self, store: &Store, row: usize, out: &mut [f32]) {
        let slice = |span: &Span| {
            let stride = span.len / self.rows;
            &store.bytes(span)[row * stride..(row + 1) * stride]
        };
        let data = slice(&self.data);
        if let Format::Mxfp4(scales) = &self.format {
            return dequant_mxfp4_row(data, slice(scales), out);
        }
        for (x, &b) in out.iter_mut().zip(data.as_chunks().0) {
            *x = bf16_from_bytes(b);
        }
        if let Format::Fp8(scales) = &self.format {
            for (x, scale) in out.chunks_mut(MX_BLOCK).zip(f32s_from_bytes(slice(scales))) {
                for x in x {
                    let q = f32_to_e4m3fn((*x / scale).clamp(-FP8_MAX, FP8_MAX));
                    *x = e4m3fn_to_f32(q) * scale;
                }
            }
        } else if let Format::Fp8Dynamic = &self.format {
            for x in out.chunks_mut(MX_BLOCK) {
                let amax = x.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
                let scale = mxfp8_dynamic_scale(amax);
                for x in x {
                    let q = f32_to_e4m3fn((*x / scale).clamp(-FP8_MAX, FP8_MAX));
                    *x = e4m3fn_to_f32(q) * scale;
                }
            }
        }
    }

    /// `x @ W^T` in FP32 for `[tokens, cols]` inputs.
    fn apply_f32(&self, store: &Store, x: &[f32]) -> Vec<f32> {
        assert_eq!(x.len() % self.cols, 0, "linear input width");
        let tokens = x.len() / self.cols;
        // Computed as [rows, tokens] so that each weight row is decoded once.
        let mut by_row = vec![0f32; self.rows * tokens];
        for_each_row(&mut by_row, tokens, self.rows * x.len(), |r, out| {
            let mut weight = vec![0f32; self.cols];
            self.row(store, r, &mut weight);
            for (y, x) in out.iter_mut().zip(x.chunks_exact(self.cols)) {
                *y = dot(&weight, x);
            }
        });
        if tokens == 1 {
            return by_row;
        }
        let mut out = vec![0f32; by_row.len()];
        for (r, values) in by_row.chunks_exact(tokens).enumerate() {
            for (t, &y) in values.iter().enumerate() {
                out[t * self.rows + r] = y;
            }
        }
        out
    }

    /// `x @ W^T` rounded to BF16.
    fn apply(&self, store: &Store, x: &[f32]) -> Vec<f32> {
        let mut out = self.apply_f32(store, x);
        out.iter_mut().for_each(|y| *y = bf16_round(*y));
        out
    }
}

/// Finds tensors under one or two prefixes, tried in order.
struct Loader<'a> {
    store: &'a Store,
    prefixes: Vec<String>,
    fp8: bool,
    fp8_gdp: bool,
}

impl Loader<'_> {
    fn name(&self, suffix: &str) -> String {
        let mut names = self.prefixes.iter().map(|p| format!("{p}{suffix}"));
        let first = names.next().expect("a loader has a prefix");
        if self.store.by_name.contains_key(&first) {
            return first;
        }
        // Missing everywhere: the lookup reports the primary name.
        names
            .find(|n| self.store.by_name.contains_key(n))
            .unwrap_or(first)
    }

    fn floats(&self, suffix: &str, shape: &[usize]) -> Result<Vec<f32>, String> {
        self.store.floats(&self.name(suffix), shape)
    }

    fn matrix(&self, module: &str, rows: usize, cols: usize) -> Result<Matrix, String> {
        let name = self.name(&format!("{module}.weight"));
        let data = self.store.span(&name, DType::BF16, &[rows, cols])?;
        let scale = self.name(&format!("{module}.qscale_weight"));
        let format = if self.fp8 && self.store.by_name.contains_key(&scale) {
            let values = self
                .store
                .floats(&scale, &[rows, cols.div_ceil(MX_BLOCK)])?;
            if values
                .iter()
                .any(|&s| !s.is_normal() || s < 0.0 || ceil_pow2_f32(s) != s)
            {
                return Err(format!("tensor '{scale}' must hold positive powers of two"));
            }
            Format::Fp8(
                self.store
                    .span(&scale, DType::F32, &[rows, cols.div_ceil(MX_BLOCK)])?,
            )
        } else {
            Format::Bf16
        };
        Ok(Matrix {
            data,
            format,
            rows,
            cols,
        })
    }

    fn gdp_matrix(&self, module: &str, rows: usize, cols: usize) -> Result<Matrix, String> {
        let name = self.name(&format!("{module}.weight"));
        let data = self.store.span(&name, DType::BF16, &[rows, cols])?;
        let format = if self.fp8_gdp {
            Format::Fp8Dynamic
        } else {
            Format::Bf16
        };
        Ok(Matrix {
            data,
            format,
            rows,
            cols,
        })
    }

    fn mxfp4(&self, module: &str, rows: usize, cols: usize) -> Result<Matrix, String> {
        let name = self.name(&format!("{module}.weight"));
        let data = self
            .store
            .span(&name, DType::U8, &[rows, cols.div_ceil(2)])?;
        let scales = self.store.span(
            &format!("{name}_scale"),
            DType::U8,
            &[rows, cols.div_ceil(MX_BLOCK)],
        )?;
        Ok(Matrix {
            data,
            format: Format::Mxfp4(scales),
            rows,
            cols,
        })
    }
}

// ---------------------------------------------------------------------------
// Wide residual
// ---------------------------------------------------------------------------

/// One RMS-normalized read of the residual streams.
struct Read {
    logit: Vec<f32>,
    norm: Vec<f32>,
}

impl Read {
    fn load(l: &Loader, logit: &str, norm: &str, cfg: &Config) -> Result<Self, String> {
        Ok(Self {
            logit: l.floats(logit, &[cfg.streams])?,
            norm: l.floats(norm, &[cfg.dim])?,
        })
    }

    /// `streams` is `[tokens, streams, dim]`.
    fn apply(&self, streams: &[f32], eps: f32) -> Vec<f32> {
        let dim = self.norm.len();
        let mut out = Vec::with_capacity(streams.len() / self.logit.len());
        for token in streams.chunks_exact(self.logit.len() * dim) {
            let mut mix = vec![0f32; dim];
            for (&logit, stream) in self.logit.iter().zip(token.chunks_exact(dim)) {
                let factor = bf16_round(sigmoid(logit));
                for (m, &x) in mix.iter_mut().zip(stream) {
                    *m = factor.mul_add(x, *m);
                }
            }
            mix.iter_mut().for_each(|m| *m = bf16_round(*m));
            out.extend(rms_norm(&mix, &self.norm, eps));
        }
        out
    }
}

struct Connection {
    read: Read,
    write_logit: Vec<f32>,
    retention_logit: Vec<f32>,
}

impl Connection {
    fn load(l: &Loader, branch: &str, cfg: &Config) -> Result<Self, String> {
        let logit = |name: &str| l.floats(&format!("{branch}_connection.{name}"), &[cfg.streams]);
        Ok(Self {
            read: Read::load(
                l,
                &format!("{branch}_connection.reader.read_logit"),
                &format!("{branch}_norm.weight"),
                cfg,
            )?,
            write_logit: logit("writer.write_logit")?,
            retention_logit: logit("writer.discount.retention_logit")?,
        })
    }

    fn write(&self, streams: &mut [f32], update: &[f32], max_forget: f32) {
        let dim = self.read.norm.len();
        let n = self.write_logit.len();
        for (token, update) in streams
            .chunks_exact_mut(n * dim)
            .zip(update.chunks_exact(dim))
        {
            for (s, stream) in token.chunks_exact_mut(dim).enumerate() {
                let write = 2.0 * sigmoid(self.write_logit[s]);
                let retention = sigmoid(-self.retention_logit[s]).mul_add(-max_forget, 1.0);
                for (x, &u) in stream.iter_mut().zip(update) {
                    *x = bf16_round(u.mul_add(write, *x * retention));
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Gated DeltaProduct
// ---------------------------------------------------------------------------

struct Gdp {
    cfg: GdpConfig,
    eps: f32,
    wq: Matrix,
    wk: Matrix,
    wv: Matrix,
    wo_gate: Matrix,
    w_decay: Matrix,
    w_beta: Matrix,
    wo: Matrix,
    /// `[q | k | v channels, kernel]`, oldest input first.
    conv: Vec<f32>,
    a_log: Vec<f32>,
    dt_bias: Vec<f32>,
    o_norm: Vec<f32>,
}

struct GdpState {
    /// `[channels, kernel - 1]` raw inputs, oldest first.
    conv: Vec<f32>,
    /// `[heads, v_dim, k_dim]`.
    s: Vec<f32>,
}

/// One causal depthwise convolution step with SiLU, shifting `raw` into `state`.
fn conv_step(weight: &[f32], state: &mut [f32], raw: &[f32], kernel: usize) -> Vec<f32> {
    let past = kernel - 1;
    raw.iter()
        .enumerate()
        .map(|(c, &x)| {
            let w = &weight[c * kernel..(c + 1) * kernel];
            let history = &mut state[c * past..(c + 1) * past];
            let mut sum = 0f32;
            for (&w, &h) in w.iter().zip(history.iter()) {
                sum += w * h;
            }
            sum += w[past] * x;
            if past > 0 {
                history.rotate_left(1);
                history[past - 1] = x;
            }
            bf16_round(silu(sum))
        })
        .collect()
}

fn unit(x: &[f32]) -> Vec<f32> {
    let norm = (dot(x, x) + QK_NORM_EPS).sqrt();
    x.iter().map(|&v| v / norm).collect()
}

/// One token of the gated delta rule for one head: decay the state, apply the
/// Householder updates in order, then read it with `q`.
fn delta_rule(
    s: &mut [f32],
    q: &[f32],
    k: &[f32],
    v: &[f32],
    decay: f32,
    beta: &[f32],
) -> Vec<f32> {
    let k_dim = q.len();
    let v_dim = s.len() / k_dim;
    s.iter_mut().for_each(|x| *x *= decay);
    for (r, &beta) in beta.iter().enumerate() {
        let k = unit(&k[r * k_dim..(r + 1) * k_dim]);
        for (row, &v) in s
            .chunks_exact_mut(k_dim)
            .zip(&v[r * v_dim..(r + 1) * v_dim])
        {
            let delta = (v - dot(row, &k)) * beta;
            for (s, &k) in row.iter_mut().zip(&k) {
                *s += delta * k;
            }
        }
    }
    let scale = rsqrt(k_dim as f32);
    let q: Vec<f32> = unit(q).iter().map(|&x| x * scale).collect();
    s.chunks_exact(k_dim)
        .map(|row| bf16_round(dot(row, &q)))
        .collect()
}

impl Gdp {
    fn load(l: &Loader, cfg: &Config) -> Result<Self, String> {
        let g = cfg.gdp.clone();
        let q = g.heads * g.k_dim;
        let k = q * g.householder;
        let out = g.heads * g.v_dim;
        let v = out * g.householder;
        let mut conv = l.floats("attention.q_conv1d.weight", &[q, g.conv])?;
        conv.extend(l.floats("attention.k_conv1d.weight", &[k, g.conv])?);
        conv.extend(l.floats("attention.v_conv1d.weight", &[v, g.conv])?);
        Ok(Self {
            eps: cfg.eps,
            wq: l.gdp_matrix("attention.wq", q, cfg.dim)?,
            wk: l.gdp_matrix("attention.wk", k, cfg.dim)?,
            wv: l.gdp_matrix("attention.wv", v, cfg.dim)?,
            wo_gate: l.gdp_matrix("attention.wo_gate", out, cfg.dim)?,
            w_decay: l.gdp_matrix("attention.w_decay", g.heads, cfg.dim)?,
            w_beta: l.gdp_matrix("attention.w_beta", g.heads * g.householder, cfg.dim)?,
            wo: l.gdp_matrix("attention.wo", cfg.dim, out)?,
            conv,
            a_log: l.floats("attention.decay.A_log", &[g.heads])?,
            dt_bias: l.floats("attention.decay.dt_bias", &[g.heads])?,
            o_norm: l.floats("attention.o_norm.weight", &[out])?,
            cfg: g,
        })
    }

    fn new_state(&self) -> GdpState {
        let g = &self.cfg;
        let channels = self.conv.len() / g.conv;
        GdpState {
            conv: vec![0.0; channels * (g.conv - 1)],
            s: vec![0.0; g.heads * g.v_dim * g.k_dim],
        }
    }

    fn forward(&self, store: &Store, x: &[f32], state: &mut GdpState) -> Vec<f32> {
        let g = &self.cfg;
        let [q, k, v, gate, decay, beta] = [
            &self.wq,
            &self.wk,
            &self.wv,
            &self.wo_gate,
            &self.w_decay,
            &self.w_beta,
        ]
        .map(|m| m.apply(store, x));
        let row =
            |values: &[f32], m: &Matrix, t: usize| values[t * m.rows..(t + 1) * m.rows].to_vec();
        let mut normed = Vec::with_capacity(gate.len());
        for t in 0..x.len() / self.wq.cols {
            let mut raw = row(&q, &self.wq, t);
            raw.extend(row(&k, &self.wk, t));
            raw.extend(row(&v, &self.wv, t));
            let mixed = conv_step(&self.conv, &mut state.conv, &raw, g.conv);
            let (q, kv) = mixed.split_at(self.wq.rows);
            let (k, v) = kv.split_at(self.wk.rows);
            let gate = row(&gate, &self.wo_gate, t);
            let decay = row(&decay, &self.w_decay, t);
            let beta = row(&beta, &self.w_beta, t);
            for (h, s) in state.s.chunks_exact_mut(g.v_dim * g.k_dim).enumerate() {
                let log_decay = -self.a_log[h].exp() * softplus(decay[h] + self.dt_bias[h]);
                let beta: Vec<f32> = beta[h * g.householder..(h + 1) * g.householder]
                    .iter()
                    .map(|&b| sigmoid(b))
                    .collect();
                let (k_width, v_width) = (g.householder * g.k_dim, g.householder * g.v_dim);
                let o = delta_rule(
                    s,
                    &q[h * g.k_dim..(h + 1) * g.k_dim],
                    &k[h * k_width..(h + 1) * k_width],
                    &v[h * v_width..(h + 1) * v_width],
                    log_decay.exp(),
                    &beta,
                );
                let head = h * g.v_dim..(h + 1) * g.v_dim;
                // Gate before the per-head norm (`norm_before_gate = false`).
                let z: Vec<f32> = o
                    .iter()
                    .zip(&gate[head.clone()])
                    .map(|(&o, &g)| o * silu(g))
                    .collect();
                normed.extend(rms_norm(&z, &self.o_norm[head], self.eps));
            }
        }
        self.wo.apply(store, &normed)
    }
}

// ---------------------------------------------------------------------------
// Sparse MQA with the lightning indexer
// ---------------------------------------------------------------------------

struct Dsa {
    cfg: DsaConfig,
    heads: usize,
    head_dim: usize,
    wq: Matrix,
    wk: Matrix,
    wv: Matrix,
    wo: Matrix,
    q_norm: (Vec<f32>, Vec<f32>),
    k_norm: (Vec<f32>, Vec<f32>),
    wq_b: Matrix,
    index_wk: Matrix,
    weights_proj: Matrix,
}

/// Append-only cache: one KV row and one indexer row per token.
#[derive(Default)]
struct DsaState {
    kv: Vec<u8>,
    index: Vec<u8>,
    index_scale: Vec<f32>,
}

/// Indexer scores of one query against every cached key.
fn indexer_scores(query: &[f32], weights: &[f32], keys: &[f32], key_scales: &[f32]) -> Vec<f32> {
    let dim = query.len() / weights.len();
    keys.chunks_exact(dim)
        .zip(key_scales)
        .map(|(key, &key_scale)| {
            let mut sum = 0f32;
            for (&w, q) in weights.iter().zip(query.chunks_exact(dim)) {
                sum += w * dot(q, key).max(0.0);
            }
            sum * key_scale
        })
        .collect()
}

/// Softmax attention of one query head over the selected rows, rounded to BF16.
fn attend(q: &[f32], keys: &[f32], values: &[f32], selected: &[usize], scale: f32) -> Vec<f32> {
    let dim = q.len();
    let logits: Vec<f32> = selected
        .iter()
        .map(|&j| dot(q, &keys[j * dim..(j + 1) * dim]) * scale)
        .collect();
    let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut total = 0f64;
    let mut out = vec![0f64; dim];
    for (&j, &logit) in selected.iter().zip(&logits) {
        let p = (logit - max).exp() as f64;
        total += p;
        for (o, &v) in out.iter_mut().zip(&values[j * dim..(j + 1) * dim]) {
            *o += p * v as f64;
        }
    }
    out.iter()
        .map(|&o| bf16_round((o / total) as f32))
        .collect()
}

impl Dsa {
    fn load(l: &Loader, cfg: &Config, dsa: &DsaConfig) -> Result<Self, String> {
        let (dim, hd) = (cfg.dim, cfg.head_dim);
        let norm = |name: &str, n: usize| -> Result<_, String> {
            Ok((
                l.floats(&format!("attention.indexer.{name}.weight"), &[n])?,
                l.floats(&format!("attention.indexer.{name}.bias"), &[n])?,
            ))
        };
        Ok(Self {
            heads: cfg.heads,
            head_dim: hd,
            wq: l.matrix("attention.wq", cfg.heads * hd, dim)?,
            wk: l.matrix("attention.wk", hd, dim)?,
            wv: l.matrix("attention.wv", hd, dim)?,
            wo: l.matrix("attention.wo", dim, cfg.heads * hd)?,
            q_norm: norm("q_input_norm", dim)?,
            k_norm: norm("k_norm", dsa.index_dim)?,
            wq_b: l.matrix(
                "attention.indexer.wq_b",
                dsa.index_heads * dsa.index_dim,
                dim,
            )?,
            index_wk: l.matrix("attention.indexer.wk", dsa.index_dim, dim)?,
            weights_proj: l.matrix("attention.indexer.weights_proj", dsa.index_heads, dim)?,
            cfg: dsa.clone(),
        })
    }

    fn kv_row_bytes(&self) -> usize {
        if self.cfg.fp8_kv {
            fp8_kv_row_bytes(self.head_dim)
        } else {
            4 * self.head_dim
        }
    }

    fn push_kv(&self, state: &mut DsaState, k: &[f32], v: &[f32]) {
        if self.cfg.fp8_kv {
            let start = state.kv.len();
            state.kv.resize(start + self.kv_row_bytes(), 0);
            quant_fp8_kv_row(k, v, &mut state.kv[start..]);
        } else {
            for x in k.iter().chain(v) {
                state.kv.extend(((x.to_bits() >> 16) as u16).to_le_bytes());
            }
        }
    }

    /// Dequantizes every cached row to `(keys, values)`.
    fn cached_kv(&self, state: &DsaState) -> (Vec<f32>, Vec<f32>) {
        let hd = self.head_dim;
        let rows = state.kv.len() / self.kv_row_bytes();
        let (mut keys, mut values) = (vec![0f32; rows * hd], vec![0f32; rows * hd]);
        for ((row, k), v) in state
            .kv
            .chunks_exact(self.kv_row_bytes())
            .zip(keys.chunks_exact_mut(hd))
            .zip(values.chunks_exact_mut(hd))
        {
            if self.cfg.fp8_kv {
                dequant_fp8_kv_row(row, k, v);
            } else {
                for (x, &b) in k.iter_mut().chain(v).zip(row.as_chunks().0) {
                    *x = bf16_from_bytes(b);
                }
            }
        }
        (keys, values)
    }

    fn forward(&self, store: &Store, x: &[f32], state: &mut DsaState) -> Vec<f32> {
        let (dim, hd) = (self.wq.cols, self.head_dim);
        let (index_dim, index_heads) = (self.cfg.index_dim, self.cfg.index_heads);
        let tokens = x.len() / dim;
        let start = state.index_scale.len();

        let [q, k, v, index_k, index_w] = [
            &self.wq,
            &self.wk,
            &self.wv,
            &self.index_wk,
            &self.weights_proj,
        ]
        .map(|m| m.apply(store, x));
        let q_in: Vec<f32> = x
            .chunks_exact(dim)
            .flat_map(|x| layer_norm(x, &self.q_norm.0, &self.q_norm.1, self.cfg.index_eps))
            .collect();
        let index_q = self.wq_b.apply(store, &q_in);

        for t in 0..tokens {
            self.push_kv(state, &k[t * hd..(t + 1) * hd], &v[t * hd..(t + 1) * hd]);
            let key = &index_k[t * index_dim..(t + 1) * index_dim];
            let key = layer_norm(key, &self.k_norm.0, &self.k_norm.1, self.cfg.index_eps);
            let end = state.index.len();
            state.index.resize(end + index_dim, 0);
            state
                .index_scale
                .push(quant_indexer_vec(&key, &mut state.index[end..]));
        }
        let (keys, values) = self.cached_kv(state);
        let index_keys: Vec<f32> = state.index.iter().map(|&b| e4m3fn_to_f32(b)).collect();
        let weight_scale = ((index_dim as f64).powf(-0.5) * (index_heads as f64).powf(-0.5)) as f32;
        let scale = (hd as f64).powf(-0.5) as f32;

        let width = self.heads * hd;
        let mut attended = vec![0f32; tokens * width];
        let work = tokens * (start + tokens) * width;
        for_each_row(&mut attended, width, work, |t, out| {
            // Row `t` sees keys up to its own position only.
            let visible = start + t + 1;
            let selected = if visible <= self.cfg.topk {
                (0..visible).collect()
            } else {
                let mut query = Vec::with_capacity(index_heads * index_dim);
                let mut weights = Vec::with_capacity(index_heads);
                for h in 0..index_heads {
                    let at = t * index_heads + h;
                    let mut fp8 = vec![0u8; index_dim];
                    let head = &index_q[at * index_dim..(at + 1) * index_dim];
                    let q_scale = quant_indexer_vec(head, &mut fp8);
                    query.extend(fp8.iter().map(|&b| e4m3fn_to_f32(b)));
                    weights.push(index_w[at] * q_scale * weight_scale);
                }
                let scores = indexer_scores(
                    &query,
                    &weights,
                    &index_keys[..visible * index_dim],
                    &state.index_scale[..visible],
                );
                top_k(&scores, self.cfg.topk)
            };
            for (h, out) in out.chunks_exact_mut(hd).enumerate() {
                let q = &q[t * width + h * hd..t * width + (h + 1) * hd];
                out.copy_from_slice(&attend(q, &keys, &values, &selected, scale));
            }
        });
        self.wo.apply(store, &attended)
    }
}

// ---------------------------------------------------------------------------
// Feed-forward layers
// ---------------------------------------------------------------------------

struct Mlp {
    w1: Matrix,
    w2: Matrix,
    clamp: f32,
}

impl Mlp {
    fn dense(l: &Loader, module: &str, hidden: usize, cfg: &Config) -> Result<Self, String> {
        Ok(Self {
            w1: l.matrix(&format!("{module}.w1"), hidden, cfg.dim)?,
            w2: l.matrix(&format!("{module}.w2"), cfg.dim, hidden)?,
            clamp: cfg.clamp,
        })
    }

    fn forward(&self, store: &Store, x: &[f32]) -> Vec<f32> {
        let mut h = self.w1.apply(store, x);
        h.iter_mut()
            .for_each(|h| *h = clamped_relu2(*h, self.clamp));
        self.w2.apply(store, &h)
    }
}

/// Top-k experts and weights of one token: biased scores select, unbiased scores
/// weigh, renormalized to sum to `scale`.
fn route(logits: &[f32], biases: &[f32], k: usize, scale: f32) -> Vec<(usize, f32)> {
    let scores: Vec<f32> = logits.iter().map(|&l| sigmoid(l)).collect();
    let keys: Vec<f32> = scores.iter().zip(biases).map(|(&s, &b)| s + b).collect();
    let ids = top_k(&keys, k);
    let total = ids.iter().map(|&i| scores[i] as f64).sum::<f64>() as f32;
    ids.into_iter()
        .map(|i| (i, scores[i] / total * scale))
        .collect()
}

struct Moe {
    cfg: MoeConfig,
    eps: f32,
    gate: Matrix,
    biases: Vec<f32>,
    down: Matrix,
    norm: Vec<f32>,
    up: Matrix,
    experts: Vec<Mlp>,
    shared: Mlp,
}

impl Moe {
    fn load(l: &Loader, cfg: &Config) -> Result<Self, String> {
        let m = cfg.moe.clone();
        let experts = (0..m.experts)
            .map(|e| {
                Ok(Mlp {
                    w1: l.mxfp4(&format!("experts.{e}.w1"), m.hidden, m.latent)?,
                    w2: l.mxfp4(&format!("experts.{e}.w2"), m.latent, m.hidden)?,
                    clamp: cfg.clamp,
                })
            })
            .collect::<Result<_, String>>()?;
        Ok(Self {
            eps: cfg.eps,
            gate: l.matrix("gate", m.experts, cfg.dim)?,
            biases: l.floats("router_biases", &[m.experts])?,
            down: l.matrix("routed_expert_down_proj", m.latent, cfg.dim)?,
            norm: l.floats("routed_expert_norm.weight", &[m.latent])?,
            up: l.matrix("routed_expert_up_proj", cfg.dim, m.latent)?,
            experts,
            shared: Mlp::dense(l, "shared_experts", m.shared_hidden, cfg)?,
            cfg: m,
        })
    }

    fn routed(&self, store: &Store, shortcut: &[f32]) -> Vec<f32> {
        let latent = self.cfg.latent;
        let logits = self.gate.apply_f32(store, shortcut);
        let inputs = self.down.apply(store, shortcut);
        let mut normed = Vec::with_capacity(inputs.len());
        for (logits, input) in logits
            .chunks_exact(self.cfg.experts)
            .zip(inputs.chunks_exact(latent))
        {
            let mut sum = vec![0f32; latent];
            for (id, weight) in route(logits, &self.biases, self.cfg.topk, self.cfg.scale) {
                for (s, y) in sum.iter_mut().zip(self.experts[id].forward(store, input)) {
                    *s += weight * y;
                }
            }
            sum.iter_mut().for_each(|s| *s = bf16_round(*s));
            normed.extend(rms_norm(&sum, &self.norm, self.eps));
        }
        self.up.apply(store, &normed)
    }

    /// `(routed, shared)`: experts read the shortcut, the shared MLP the FFN input.
    fn forward(&self, store: &Store, shortcut: &[f32], ffn_in: &[f32]) -> (Vec<f32>, Vec<f32>) {
        (
            self.routed(store, shortcut),
            self.shared.forward(store, ffn_in),
        )
    }
}

fn add(a: &[f32], b: &[f32]) -> Vec<f32> {
    a.iter().zip(b).map(|(&a, &b)| a + b).collect()
}

// ---------------------------------------------------------------------------
// Decoder blocks
// ---------------------------------------------------------------------------

enum Mixer {
    Gdp(Box<Gdp>),
    Dsa(Box<Dsa>),
}

enum MixerState {
    Gdp(GdpState),
    Dsa(DsaState),
}

enum Ffn {
    None,
    Dense {
        connection: Connection,
        mlp: Mlp,
    },
    Moe {
        connection: Connection,
        shortcut: Read,
        moe: Box<Moe>,
    },
}

struct Block {
    connection: Connection,
    mixer: Mixer,
    ffn: Ffn,
}

impl Block {
    fn load(
        store: &Store,
        cfg: &Config,
        spec: BlockSpec,
        fp8: bool,
        fp8_gdp: bool,
    ) -> Result<Self, String> {
        let sublayer = |i: usize| format!("layers.{i}.");
        let mixer = Loader {
            store,
            prefixes: vec![sublayer(spec.mixer)],
            fp8,
            fp8_gdp,
        };
        // The published checkpoint keeps dense FFN tensors at the FFN sublayer and
        // every MoE block tensor, `ffn_norm` and `ffn_connection` included, at the
        // mixer sublayer. Accept either place for both.
        let (own, other) = match spec.ffn {
            FfnKind::Moe => (spec.mixer, spec.mixer + 1),
            _ => (spec.mixer + 1, spec.mixer),
        };
        let ffn = Loader {
            store,
            prefixes: vec![sublayer(own), sublayer(other)],
            fp8,
            fp8_gdp: false,
        };
        Ok(Self {
            connection: Connection::load(&mixer, "attention", cfg)?,
            mixer: if spec.gdp {
                Mixer::Gdp(Box::new(Gdp::load(&mixer, cfg)?))
            } else {
                Mixer::Dsa(Box::new(Dsa::load(&mixer, cfg, &cfg.dsa)?))
            },
            ffn: match spec.ffn {
                FfnKind::None => Ffn::None,
                FfnKind::Dense => Ffn::Dense {
                    connection: Connection::load(&ffn, "ffn", cfg)?,
                    mlp: Mlp::dense(&ffn, "ffn.ffn", cfg.dense_hidden, cfg)?,
                },
                FfnKind::Moe => Ffn::Moe {
                    connection: Connection::load(&ffn, "ffn", cfg)?,
                    shortcut: Read::load(
                        &ffn,
                        "shortcut_moe_reader.read_logit",
                        "shortcut_moe_pre_norm.weight",
                        cfg,
                    )?,
                    moe: Box::new(Moe::load(&ffn, cfg)?),
                },
            },
        })
    }

    fn new_state(&self) -> MixerState {
        match &self.mixer {
            Mixer::Gdp(gdp) => MixerState::Gdp(gdp.new_state()),
            Mixer::Dsa(_) => MixerState::Dsa(DsaState::default()),
        }
    }

    fn forward(&self, store: &Store, cfg: &Config, streams: &mut [f32], state: &mut MixerState) {
        let mixer_in = self.connection.read.apply(streams, cfg.eps);
        // The routed experts read the streams from before the mixer's write.
        let shortcut_in = match &self.ffn {
            Ffn::Moe { shortcut, .. } => shortcut.apply(streams, cfg.eps),
            _ => Vec::new(),
        };
        let mixed = match (&self.mixer, state) {
            (Mixer::Gdp(gdp), MixerState::Gdp(state)) => gdp.forward(store, &mixer_in, state),
            (Mixer::Dsa(dsa), MixerState::Dsa(state)) => dsa.forward(store, &mixer_in, state),
            _ => unreachable!("states are created by their own block"),
        };
        self.connection.write(streams, &mixed, cfg.max_forget);
        match &self.ffn {
            Ffn::None => {}
            Ffn::Dense { connection, mlp } => {
                let update = mlp.forward(store, &connection.read.apply(streams, cfg.eps));
                connection.write(streams, &update, cfg.max_forget);
            }
            Ffn::Moe {
                connection, moe, ..
            } => {
                let ffn_in = connection.read.apply(streams, cfg.eps);
                let (routed, shared) = moe.forward(store, &shortcut_in, &ffn_in);
                connection.write(streams, &add(&routed, &shared), cfg.max_forget);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// MTP drafter
// ---------------------------------------------------------------------------

struct Mtp {
    norm_e: Vec<f32>,
    norm_h: Vec<f32>,
    linear: Matrix,
    attention_norm: Vec<f32>,
    shortcut_norm: Vec<f32>,
    ffn_norm: Vec<f32>,
    dsa: Dsa,
    moe: Moe,
    norm: Vec<f32>,
    state: DsaState,
}

impl Mtp {
    fn load(store: &Store, cfg: &Config, dsa: &DsaConfig, fp8: bool) -> Result<Self, String> {
        let top = Loader {
            store,
            prefixes: vec!["mtp_".into()],
            fp8,
            fp8_gdp: false,
        };
        let layer = Loader {
            store,
            prefixes: vec!["mtp_layers.0.".into()],
            fp8,
            fp8_gdp: false,
        };
        let norm = |l: &Loader, name: &str| l.floats(&format!("{name}.weight"), &[cfg.dim]);
        Ok(Self {
            norm_e: norm(&top, "norm_e")?,
            norm_h: norm(&top, "norm_h")?,
            linear: top.matrix("linear", cfg.dim, 2 * cfg.dim)?,
            attention_norm: norm(&layer, "attention_norm")?,
            shortcut_norm: norm(&layer, "shortcut_moe_pre_norm")?,
            ffn_norm: norm(&layer, "ffn_norm")?,
            dsa: Dsa::load(&layer, cfg, dsa)?,
            moe: Moe::load(&layer, cfg)?,
            norm: norm(&top, "norm")?,
            state: DsaState::default(),
        })
    }

    /// One token: returns the normalized hidden state that feeds the LM head and
    /// the next draft step.
    fn step(
        &mut self,
        store: &Store,
        eps: f32,
        embedding: &[f32],
        prev_hidden: &[f32],
    ) -> Vec<f32> {
        let mut input = rms_norm(embedding, &self.norm_e, eps);
        input.extend(rms_norm(prev_hidden, &self.norm_h, eps));
        let x = self.linear.apply(store, &input);

        let shortcut = rms_norm(&x, &self.shortcut_norm, eps);
        let attention_in = rms_norm(&x, &self.attention_norm, eps);
        let attended = self.dsa.forward(store, &attention_in, &mut self.state);
        let sum = add(&x, &attended);
        let ffn_in = rms_norm(&sum, &self.ffn_norm, eps);
        let residual: Vec<f32> = sum.into_iter().map(bf16_round).collect();

        let (routed, shared) = self.moe.forward(store, &shortcut, &ffn_in);
        let update: Vec<f32> = add(&routed, &shared).into_iter().map(bf16_round).collect();
        rms_norm(&add(&residual, &update), &self.norm, eps)
    }
}

// ---------------------------------------------------------------------------
// Engine
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, Default)]
pub struct RefOptions {
    /// Quantize to FP8 every trunk weight that ships a `qscale_weight`.
    pub fp8_trunk: bool,
    /// Dynamically quantize Gated DeltaProduct projections to MXFP8.
    pub fp8_gdp: bool,
    /// Load the MTP drafter.
    pub load_mtp: bool,
}

/// Single-sequence CPU reference engine. Weights stay in the mapped checkpoint.
pub struct NemoChonkRefEngine {
    store: Store,
    cfg: Config,
    embeddings: Matrix,
    blocks: Vec<Block>,
    readout: Read,
    output: Matrix,
    mtp: Option<Mtp>,
    states: Vec<MixerState>,
    pos: usize,
    last_hidden: Vec<f32>,
}

impl NemoChonkRefEngine {
    pub fn load(model_dir: &Path, opts: RefOptions) -> Result<Self, String> {
        let cfg = Config::parse(&read_json(&model_dir.join("params.json"))?)?;
        let store = Store::open(model_dir)?;
        let blocks = parse_pattern(&cfg.pattern)?
            .into_iter()
            .map(|spec| Block::load(&store, &cfg, spec, opts.fp8_trunk, opts.fp8_gdp))
            .collect::<Result<Vec<_>, _>>()?;
        let top = Loader {
            store: &store,
            prefixes: vec![String::new()],
            fp8: opts.fp8_trunk,
            fp8_gdp: false,
        };
        let embeddings = top.matrix("tok_embeddings", cfg.vocab, cfg.dim)?;
        let output = top.matrix("output", cfg.vocab, cfg.dim)?;
        let readout = Read::load(
            &top,
            "wide_residual_readout.read_logit",
            "norm.weight",
            &cfg,
        )?;
        let mtp = if opts.load_mtp {
            let dsa = cfg.mtp_dsa.as_ref().ok_or("params.json has no mtp block")?;
            Some(Mtp::load(&store, &cfg, dsa, opts.fp8_trunk)?)
        } else {
            None
        };
        let states = blocks.iter().map(Block::new_state).collect();
        Ok(Self {
            store,
            cfg,
            embeddings,
            blocks,
            readout,
            output,
            mtp,
            states,
            pos: 0,
            last_hidden: Vec::new(),
        })
    }

    /// Clears the target and MTP state.
    pub fn reset(&mut self) {
        self.states = self.blocks.iter().map(Block::new_state).collect();
        self.pos = 0;
        self.last_hidden.clear();
        self.mtp_reset();
    }

    /// Tokens in the target's state.
    pub fn pos(&self) -> usize {
        self.pos
    }

    pub fn vocab_size(&self) -> usize {
        self.cfg.vocab
    }

    /// The last token's hidden state after the final norm; empty before any token.
    pub fn last_hidden(&self) -> &[f32] {
        &self.last_hidden
    }

    /// Appends `tokens` and returns the FP32 logits after the last one.
    pub fn prefill(&mut self, tokens: &[u32]) -> Result<Vec<f32>, String> {
        if tokens.is_empty() {
            return Err("prefill needs at least one token".into());
        }
        // Checked up front so that an error leaves the state untouched.
        tokens.iter().try_for_each(|&t| self.check_token(t))?;
        for chunk in tokens.chunks(PREFILL_CHUNK) {
            self.forward(chunk);
        }
        Ok(self.output.apply_f32(&self.store, &self.last_hidden))
    }

    pub fn decode_step(&mut self, token: u32) -> Result<Vec<f32>, String> {
        self.prefill(&[token])
    }

    /// Runs the drafter on `token`, given the hidden state that predicted it: the
    /// target's [`last_hidden`](Self::last_hidden) or the previous step's `h_next`.
    /// Returns `(logits, h_next)`.
    pub fn mtp_draft_step(
        &mut self,
        token: u32,
        prev_hidden: &[f32],
    ) -> Result<(Vec<f32>, Vec<f32>), String> {
        self.check_token(token)?;
        if prev_hidden.len() != self.cfg.dim {
            return Err(format!(
                "MTP hidden state has {} values, expected {}",
                prev_hidden.len(),
                self.cfg.dim
            ));
        }
        let embedding = self.embed(token);
        let mtp = self.mtp.as_mut().ok_or("the MTP drafter is not loaded")?;
        let hidden = mtp.step(&self.store, self.cfg.eps, &embedding, prev_hidden);
        Ok((self.output.apply_f32(&self.store, &hidden), hidden))
    }

    /// Drafts `depth` tokens greedily. Returns each token with its logits.
    pub fn mtp_draft_chain(
        &mut self,
        anchor_token: u32,
        target_hidden: &[f32],
        depth: usize,
    ) -> Result<Vec<(u32, Vec<f32>)>, String> {
        let mut token = anchor_token;
        let mut hidden = target_hidden.to_vec();
        let mut drafts = Vec::with_capacity(depth);
        for _ in 0..depth {
            let (logits, next) = self.mtp_draft_step(token, &hidden)?;
            token = argmax(&logits);
            hidden = next;
            drafts.push((token, logits));
        }
        Ok(drafts)
    }

    /// Clears the drafter's cache only.
    pub fn mtp_reset(&mut self) {
        if let Some(mtp) = &mut self.mtp {
            mtp.state = DsaState::default();
        }
    }

    fn check_token(&self, token: u32) -> Result<(), String> {
        if (token as usize) < self.cfg.vocab {
            Ok(())
        } else {
            Err(format!(
                "token {token} is outside the vocabulary of {}",
                self.cfg.vocab
            ))
        }
    }

    fn embed(&self, token: u32) -> Vec<f32> {
        let mut out = vec![0f32; self.cfg.dim];
        self.embeddings.row(&self.store, token as usize, &mut out);
        out
    }

    fn forward(&mut self, tokens: &[u32]) {
        let mut streams = Vec::with_capacity(tokens.len() * self.cfg.streams * self.cfg.dim);
        for &token in tokens {
            streams.extend(self.embed(token).repeat(self.cfg.streams));
        }
        for (block, state) in self.blocks.iter().zip(&mut self.states) {
            block.forward(&self.store, &self.cfg, &mut streams, state);
        }
        let last = &streams[streams.len() - self.cfg.streams * self.cfg.dim..];
        self.last_hidden = self.readout.apply(last, self.cfg.eps);
        self.pos += tokens.len();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicUsize, Ordering as AtomicOrdering};

    use serde_json::json;

    // --- Number formats ---

    #[test]
    fn bf16_rounds_to_nearest_even() {
        let f = f32::from_bits;
        assert_eq!(
            bf16_round(f(0x3F80_8000)),
            f(0x3F80_0000),
            "tie to even, down"
        );
        assert_eq!(
            bf16_round(f(0x3F81_8000)),
            f(0x3F82_0000),
            "tie to even, up"
        );
        assert_eq!(bf16_round(f(0x3F80_8001)), f(0x3F81_0000));
        assert_eq!(bf16_round(f(0xBF80_7FFF)), f(0xBF80_0000));
        assert_eq!(bf16_round(f32::MAX), f32::INFINITY);
        assert_eq!(bf16_round(f32::NEG_INFINITY), f32::NEG_INFINITY);
        assert_eq!(bf16_round(-0.0).to_bits(), 0x8000_0000);
        assert!(bf16_round(f32::NAN).is_nan());
    }

    #[test]
    fn e4m3fn_round_trips_every_code() {
        assert_eq!(e4m3fn_to_f32(0x7E), 448.0);
        assert_eq!(e4m3fn_to_f32(0x01), 2f32.powi(-9));
        assert_eq!(e4m3fn_to_f32(0x08), 2f32.powi(-6));
        assert_eq!(e4m3fn_to_f32(0xB8), -1.0);
        for code in 0..=255u8 {
            let value = e4m3fn_to_f32(code);
            assert_eq!(value.is_nan(), code & 0x7F == 0x7F);
            assert_eq!(f32_to_e4m3fn(value), code, "{value}");
        }
    }

    #[test]
    fn e4m3fn_rounds_to_nearest_even() {
        for code in 0..0x7Eu8 {
            let (low, high) = (e4m3fn_to_f32(code), e4m3fn_to_f32(code + 1));
            let middle = (low + high) / 2.0;
            let even = if code % 2 == 0 { code } else { code + 1 };
            let above = f32::from_bits(middle.to_bits() + 1);
            let below = f32::from_bits(middle.to_bits() - 1);
            for (x, expected) in [(middle, even), (above, code + 1), (below, code)] {
                assert_eq!(f32_to_e4m3fn(x), expected, "{x}");
                assert_eq!(f32_to_e4m3fn(-x), expected | 0x80, "-{x}");
            }
        }
        // PyTorch does not saturate.
        assert_eq!(f32_to_e4m3fn(464.0), 0x7E);
        assert_eq!(f32_to_e4m3fn(464.1), 0x7F);
        assert_eq!(f32_to_e4m3fn(f32::NEG_INFINITY), 0xFF);
        assert_eq!(f32_to_e4m3fn(f32::MIN_POSITIVE), 0);
    }

    #[test]
    fn power_of_two_scales() {
        for (x, expected) in [
            (0.0, 0.0),
            (1.0, 1.0),
            (1.0001, 2.0),
            (3.0, 4.0),
            (0.3, 0.5),
        ] {
            assert_eq!(ceil_pow2_f32(x), expected);
        }
        assert_eq!(ue8m0_to_f32(0), 2f32.powi(-127));
        assert_eq!(ue8m0_to_f32(1), 2f32.powi(-126));
        assert_eq!(ue8m0_to_f32(127), 1.0);
        assert_eq!(ue8m0_to_f32(130), 8.0);
    }

    #[test]
    fn mxfp4_low_nibble_is_the_even_column() {
        let mut packed = [0u8; 32];
        packed[0] = 0xF1; // col 0 = +0.5, col 1 = -6
        packed[15] = 0x2C; // col 30 = -2, col 31 = +1
        packed[16] = 0x73; // col 32 = +1.5, col 33 = +6
        let mut out = [f32::NAN; 64];
        dequant_mxfp4_row(&packed, &[128, 126], &mut out);
        assert_eq!(out[..3], [1.0, -12.0, 0.0]);
        assert_eq!(out[30..34], [-4.0, 2.0, 0.75, 3.0]);

        let codes: Vec<u8> = (0..16).step_by(2).map(|c| c | (c + 1) << 4).collect();
        let mut out = [0f32; 16];
        dequant_mxfp4_row(&codes, &[127], &mut out);
        let positive = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];
        assert_eq!(out[..8], positive);
        assert_eq!(out[8..], positive.map(|v: f32| -v));
    }

    #[test]
    fn indexer_vector_uses_one_upward_scale() {
        let x = [3.0, -900.0, 0.0, 448.0];
        let mut q = [0u8; 4];
        let scale = quant_indexer_vec(&x, &mut q);
        assert_eq!(scale, 4.0, "900 / 448 rounds up to 4");
        assert_eq!(
            q.map(|b| e4m3fn_to_f32(b) * scale),
            [3.0, -896.0, 0.0, 448.0]
        );
        assert_eq!(quant_indexer_vec(&[0.0; 4], &mut q), 0.0);
        assert_eq!(q, [0; 4]);
    }

    #[test]
    fn fp8_kv_row_layout() {
        // Two groups per K and V: a 528-byte row, scales after the values.
        let mut k = vec![1.0f32; 256];
        let mut v = vec![2.0f32; 256];
        k[0] = 448.0;
        k[128] = 896.0;
        v[0] = 1792.0;
        v[128] = 224.0;
        let mut row = vec![0u8; 528];
        quant_fp8_kv_row(&k, &v, &mut row);
        assert_eq!(f32s_from_bytes(&row[512..]), [1.0, 2.0, 4.0, 0.5]);
        assert_eq!([row[0], row[128], row[256], row[384]], [0x7E; 4]);
        assert_eq!(e4m3fn_to_f32(row[129]), 0.5);
        let (mut k_out, mut v_out) = (vec![0f32; 256], vec![0f32; 256]);
        dequant_fp8_kv_row(&row, &mut k_out, &mut v_out);
        assert_eq!((k_out, v_out), (k, v));

        let mut small = vec![0u8; 2 * 32 + 8];
        quant_fp8_kv_row(&[448.0; 32], &[896.0; 32], &mut small);
        assert_eq!(f32s_from_bytes(&small[64..]), [1.0, 2.0]);
    }

    // --- Math ---

    #[test]
    fn clamped_relu2_values() {
        assert_eq!(clamped_relu2(-3.0, 16.0), 0.0);
        assert_eq!(clamped_relu2(0.0, 16.0), 0.0);
        assert_eq!(clamped_relu2(1e6, 16.0), 256.0);
        assert!(clamped_relu2(f32::NAN, 16.0).is_nan());
        let c = bf16_round(16.0 * (5.0f32 / 16.0).tanh());
        assert_eq!(clamped_relu2(5.0, 16.0), bf16_round(c * c));
    }

    #[test]
    fn scalar_gates() {
        assert_eq!(softplus(20.5), 20.5);
        assert!((softplus(0.0) - std::f32::consts::LN_2).abs() < 1e-7);
        assert_eq!(sigmoid(0.0), 0.5);
        assert_eq!(silu(0.0), 0.0);
        assert!((silu(1.0) - 0.731_058_6).abs() < 1e-6);
    }

    #[test]
    fn norms() {
        // mean(x^2) = 16
        assert_eq!(rms_norm(&[4.0, -4.0], &[1.0, 3.0], 0.0), [1.0, -3.0]);
        // mean 3, variance 4
        assert_eq!(
            layer_norm(&[1.0, 5.0], &[2.0, 3.0], &[0.5, 1.0], 0.0),
            [-1.5, 4.0]
        );
        // eps dominates a zero input.
        assert_eq!(rms_norm(&[0.0; 4], &[1.0; 4], 1e-5), [0.0; 4]);
    }

    #[test]
    fn top_k_prefers_the_lowest_index_on_ties() {
        assert_eq!(top_k(&[1.0, 3.0, 3.0, 2.0, 3.0], 2), [1, 2]);
        assert_eq!(top_k(&[-0.0, 0.0, -1.0], 2), [0, 1]);
        assert_eq!(top_k(&[1.0, f32::NAN, 2.0], 2), [1, 2]);
    }

    #[test]
    fn router_selects_with_bias_and_weighs_without() {
        let logits = [2.0, 0.0, 0.0, -1.0];
        // The score-space bias lifts expert 3 over the rest.
        let routes = route(&logits, &[0.0, 0.0, 0.0, 0.7], 3, 3.16);
        assert_eq!(routes.iter().map(|r| r.0).collect::<Vec<_>>(), [3, 0, 1]);
        let scores = [sigmoid(-1.0), sigmoid(2.0), 0.5];
        let total: f32 = scores.iter().sum();
        for ((_, w), s) in routes.iter().zip(scores) {
            assert!((w - s / total * 3.16).abs() < 1e-6);
        }
    }

    #[test]
    fn wide_residual_read_and_write() {
        let read = Read {
            logit: vec![0.0, 100.0],
            norm: vec![1.0, 2.0],
        };
        // mix = 0.5 * [2, 4] + 1.0 * [2, -5] = [3, -3]
        assert_eq!(read.apply(&[2.0, 4.0, 2.0, -5.0], 0.0), [1.0, -2.0]);

        let connection = Connection {
            read,
            write_logit: vec![0.0, -200.0],
            retention_logit: vec![0.0, 200.0],
        };
        let mut streams = [2.0, 4.0, 2.0, -5.0];
        connection.write(&mut streams, &[1.0, 1.0], 0.5);
        // Stream 0 keeps 1 - 0.5 * 0.5 and adds the update; stream 1 is unchanged.
        assert_eq!(streams, [2.5, 4.0, 2.0, -5.0]);
    }

    #[test]
    fn conv_reads_oldest_first_and_shifts() {
        // Each weight picks out one time step.
        let weight = [1.0, 10.0, 100.0, 1000.0];
        let mut state = [0f32; 3];
        let mut last = 0.0;
        for x in [1.0, 2.0, 3.0, 4.0] {
            last = conv_step(&weight, &mut state, &[x], 4)[0];
        }
        assert_eq!(last, bf16_round(4321.0));
        assert_eq!(state, [2.0, 3.0, 4.0]);
    }

    #[test]
    fn delta_rule_matches_a_dense_f64_model() {
        let (k_dim, v_dim, steps) = (6, 4, 3);
        let mut rng = Rng(7);
        let mut state = vec![0f32; k_dim * v_dim];
        let mut dense = vec![0f64; k_dim * v_dim];
        for _ in 0..5 {
            let q = rng.vec(k_dim, 1.0);
            let k = rng.vec(k_dim * steps, 1.0);
            let v = rng.vec(v_dim * steps, 1.0);
            let beta = [0.9, 0.5, 0.2];
            let out = delta_rule(&mut state, &q, &k, &v, 0.8, &beta);

            let norm =
                |x: &[f32]| (x.iter().map(|&x| (x as f64).powi(2)).sum::<f64>() + 1e-6).sqrt();
            // The decay applies once per token, not once per Householder step.
            dense.iter_mut().for_each(|s| *s *= 0.8f32 as f64);
            for r in 0..steps {
                let k = &k[r * k_dim..(r + 1) * k_dim];
                let n = norm(k);
                // S <- S (I - beta k k^T) + beta v k^T
                let old = dense.clone();
                for i in 0..v_dim {
                    for j in 0..k_dim {
                        let read: f64 = (0..k_dim)
                            .map(|m| old[i * k_dim + m] * k[m] as f64 / n)
                            .sum();
                        let delta = (v[r * v_dim + i] as f64 - read) * beta[r] as f64;
                        dense[i * k_dim + j] += delta * k[j] as f64 / n;
                    }
                }
            }
            let n = norm(&q) * (k_dim as f64).sqrt();
            for i in 0..v_dim {
                let o: f64 = (0..k_dim)
                    .map(|j| dense[i * k_dim + j] * q[j] as f64 / n)
                    .sum();
                assert!(
                    (out[i] as f64 - o).abs() < 5e-3 * o.abs() + 1e-5,
                    "{} {o}",
                    out[i]
                );
            }
            for (a, b) in state.iter().zip(&dense) {
                assert!((*a as f64 - b).abs() < 1e-5);
            }
        }
    }

    #[test]
    fn attention_uses_only_selected_rows() {
        let keys = [1.0, 0.0, 1.0, 0.0, 9.0, 9.0];
        let values = [2.0, 0.0, 4.0, 8.0, 99.0, 99.0];
        assert_eq!(
            attend(&[1.0, 0.0], &keys, &values, &[0, 1], 1.0),
            [3.0, 4.0]
        );
        let ln3 = 3f32.ln();
        let out = attend(
            &[ln3, 0.0],
            &[1.0, 0.0, 0.0, 0.0],
            &[4.0, 0.0, 0.0, 4.0],
            &[0, 1],
            1.0,
        );
        assert_eq!(out, [3.0, 1.0]);
    }

    #[test]
    fn indexer_score_clips_each_head() {
        // Head 0 matches the key, head 1 opposes it and must not subtract.
        let query = [1.0, 0.0, -1.0, 0.0];
        let scores = indexer_scores(&query, &[2.0, 5.0], &[3.0, 0.0, -1.0, 0.0], &[0.5, 2.0]);
        assert_eq!(scores, [3.0, 10.0]);
    }

    #[test]
    fn pattern_groups_mixers_with_their_ffn() {
        let nano = b"M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-";
        let blocks = parse_pattern(nano).unwrap();
        assert_eq!((nano.len(), blocks.len()), (72, 40));
        assert_eq!(blocks.iter().filter(|b| b.gdp).count(), 32);
        assert_eq!(blocks.iter().filter(|b| b.ffn == FfnKind::Moe).count(), 28);
        assert_eq!(blocks.iter().filter(|b| b.ffn == FfnKind::Dense).count(), 4);
        assert_eq!(
            blocks[2],
            BlockSpec {
                mixer: 4,
                gdp: true,
                ffn: FfnKind::None
            }
        );
        assert_eq!(
            blocks[3],
            BlockSpec {
                mixer: 5,
                gdp: false,
                ffn: FfnKind::Moe
            }
        );
        for bad in ["", "-M", "M-E", "Mx"] {
            assert!(parse_pattern(bad.as_bytes()).is_err(), "{bad}");
        }
    }

    // --- Synthetic checkpoint ---

    struct Rng(u64);

    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = self.0;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^ (z >> 31)
        }

        /// BF16 values in `[-amplitude, amplitude)`.
        fn vec(&mut self, n: usize, amplitude: f32) -> Vec<f32> {
            (0..n)
                .map(|_| {
                    let unit = (self.next() >> 40) as f32 / (1u64 << 23) as f32 - 1.0;
                    bf16_round(unit * amplitude)
                })
                .collect()
        }
    }

    const DIM: usize = 64;
    const VOCAB: usize = 96;
    const HEADS: usize = 2;
    const HEAD_DIM: usize = 32;
    const PATTERN: &str = "M-M*EME";

    fn params() -> Value {
        let dsa = |fp8_kv: bool| {
            json!({"topk": 4, "n_heads": 2, "head_dim": 16, "norm_eps": 1e-6,
                   "fp8_indexer": true, "fp8_kv_cache": fp8_kv})
        };
        json!({
            "dim": DIM, "n_layers": PATTERN.len(), "vocab_size": VOCAB, "norm_eps": 1e-5,
            "n_heads": HEADS, "n_kv_heads": 1, "head_dim": HEAD_DIM, "hidden_dim": 96,
            "nope": "nope", "ffn_type": "squared_relu", "squared_relu_tanh_clamp_scale": 16.0,
            "hybrid_layer_pattern": PATTERN,
            "dsa": dsa(true),
            "gdp": {"n_qk_heads": 2, "n_v_heads": 2, "qk_head_dim": 16, "v_head_dim": 8,
                    "conv_kernel_size": 4, "num_householder": 3,
                    "decay": {"activation": "softplus", "lower_bound": null}},
            "moe": {"num_experts": 6, "num_experts_per_tok": 2, "expert_hidden_dim": 64,
                    "expert_latent_dim": 32, "num_shared_experts": 1, "routed_scale": 3.16,
                    "shortcut_moe_pos1": true, "router_bias_space": "score"},
            "residual": {"wide_residual": {"num_residuals": 3, "wide_embedding": false,
                         "retention": {"max_forget": 0.1}}},
            "mtp": {"n_layers": 1, "depth": 3, "norm_strategy": "megatron", "is_moe": true,
                    "shortcut_moe": true, "dsa": dsa(false)},
        })
    }

    /// Where a MoE block's `ffn_norm` and `ffn_connection` go.
    #[derive(Clone, Copy, PartialEq)]
    enum Layout {
        /// All at the mixer sublayer, as in the published checkpoint.
        Published,
        /// At the FFN sublayer, with the experts at the mixer sublayer.
        Split,
        /// Every FFN-side tensor at the FFN sublayer.
        FfnSublayer,
    }

    struct Builder {
        rng: Rng,
        tensors: Vec<(String, &'static str, Vec<usize>, Vec<u8>)>,
    }

    impl Builder {
        fn bf16(&mut self, name: String, shape: &[usize], values: &[f32]) {
            let bytes = values
                .iter()
                .flat_map(|v| ((v.to_bits() >> 16) as u16).to_le_bytes())
                .collect();
            self.tensors.push((name, "BF16", shape.to_vec(), bytes));
        }

        fn f32(&mut self, name: String, shape: &[usize], values: &[f32]) {
            let bytes = values.iter().flat_map(|v| v.to_le_bytes()).collect();
            self.tensors.push((name, "F32", shape.to_vec(), bytes));
        }

        fn u8(&mut self, name: String, shape: &[usize], bytes: Vec<u8>) {
            self.tensors.push((name, "U8", shape.to_vec(), bytes));
        }

        fn vector(&mut self, name: String, n: usize, center: f32, spread: f32) {
            let values: Vec<f32> = self
                .rng
                .vec(n, spread)
                .iter()
                .map(|v| bf16_round(v + center))
                .collect();
            self.bf16(name, &[n], &values);
        }

        fn matrix(&mut self, module: String, rows: usize, cols: usize, qscale: bool) {
            let values = self.rng.vec(rows * cols, 2.0 / (cols as f32).sqrt());
            self.bf16(format!("{module}.weight"), &[rows, cols], &values);
            if qscale {
                let scales: Vec<f32> = values
                    .chunks_exact(cols)
                    .flat_map(|row| row.chunks(MX_BLOCK))
                    .map(|b| ceil_pow2_f32(b.iter().fold(0f32, |m, v| m.max(v.abs())) / FP8_MAX))
                    .collect();
                self.f32(
                    format!("{module}.qscale_weight"),
                    &[rows, cols / MX_BLOCK],
                    &scales,
                );
            }
        }

        fn connection(&mut self, prefix: &str, branch: &str) {
            self.vector(format!("{prefix}{branch}_norm.weight"), DIM, 1.0, 0.3);
            for logit in [
                "reader.read_logit",
                "writer.write_logit",
                "writer.discount.retention_logit",
            ] {
                self.vector(format!("{prefix}{branch}_connection.{logit}"), 3, 0.0, 2.0);
            }
        }

        fn dsa(&mut self, prefix: &str) {
            let a = format!("{prefix}attention.");
            self.matrix(format!("{a}wq"), HEADS * HEAD_DIM, DIM, true);
            self.matrix(format!("{a}wk"), HEAD_DIM, DIM, true);
            self.matrix(format!("{a}wv"), HEAD_DIM, DIM, true);
            self.matrix(format!("{a}wo"), DIM, HEADS * HEAD_DIM, true);
            self.matrix(format!("{a}indexer.wq_b"), 32, DIM, true);
            self.matrix(format!("{a}indexer.wk"), 16, DIM, false);
            self.matrix(format!("{a}indexer.weights_proj"), 2, DIM, false);
            for (norm, n) in [("q_input_norm", DIM), ("k_norm", 16)] {
                self.vector(format!("{a}indexer.{norm}.weight"), n, 1.0, 0.3);
                self.vector(format!("{a}indexer.{norm}.bias"), n, 0.0, 0.1);
            }
        }

        fn gdp(&mut self, prefix: &str) {
            let a = format!("{prefix}attention.");
            for (name, rows) in [
                ("wq", 32),
                ("wk", 96),
                ("wv", 48),
                ("wo_gate", 16),
                ("w_decay", 2),
                ("w_beta", 6),
            ] {
                self.matrix(format!("{a}{name}"), rows, DIM, false);
            }
            self.matrix(format!("{a}wo"), DIM, 16, false);
            for (name, rows) in [("q_conv1d", 32), ("k_conv1d", 96), ("v_conv1d", 48)] {
                self.matrix(format!("{a}{name}"), rows, 4, false);
            }
            self.vector(format!("{a}decay.A_log"), 2, 0.0, 1.0);
            self.vector(format!("{a}decay.dt_bias"), 2, -2.0, 1.0);
            self.vector(format!("{a}o_norm.weight"), 16, 1.0, 0.3);
        }

        fn moe(&mut self, prefix: &str) {
            self.vector(
                format!("{prefix}shortcut_moe_pre_norm.weight"),
                DIM,
                1.0,
                0.3,
            );
            self.matrix(format!("{prefix}gate"), 6, DIM, false);
            let biases = self.rng.vec(6, 0.1);
            self.f32(format!("{prefix}router_biases"), &[6], &biases);
            self.matrix(format!("{prefix}routed_expert_down_proj"), 32, DIM, false);
            self.vector(format!("{prefix}routed_expert_norm.weight"), 32, 1.0, 0.3);
            self.matrix(format!("{prefix}routed_expert_up_proj"), DIM, 32, false);
            self.matrix(format!("{prefix}shared_experts.w1"), 64, DIM, true);
            self.matrix(format!("{prefix}shared_experts.w2"), DIM, 64, true);
            for e in 0..6 {
                for (w, rows, cols) in [("w1", 64, 32), ("w2", 32, 64)] {
                    let packed = (0..rows * cols / 2)
                        .map(|_| self.rng.next() as u8)
                        .collect();
                    let scales = (0..rows * cols / 32)
                        .map(|_| 122 + (self.rng.next() % 3) as u8)
                        .collect();
                    let name = format!("{prefix}experts.{e}.{w}.weight");
                    self.u8(format!("{name}_scale"), &[rows, cols / 32], scales);
                    self.u8(name, &[rows, cols / 2], packed);
                }
            }
        }

        fn write(self, dir: &Path) {
            let mut header = serde_json::Map::new();
            let mut data = Vec::new();
            for (name, dtype, shape, bytes) in self.tensors {
                let start = data.len();
                data.extend(bytes);
                let entry =
                    json!({"dtype": dtype, "shape": shape, "data_offsets": [start, data.len()]});
                assert!(
                    header.insert(name.clone(), entry).is_none(),
                    "duplicate {name}"
                );
            }
            let header = Value::Object(header).to_string();
            let mut file = (header.len() as u64).to_le_bytes().to_vec();
            file.extend(header.as_bytes());
            file.extend(data);
            std::fs::write(dir.join("consolidated.safetensors"), file).unwrap();
        }
    }

    /// A tiny checkpoint in a temporary directory, removed on drop.
    struct TinyModel(PathBuf);

    impl TinyModel {
        fn new(layout: Layout, params: &Value) -> Self {
            static NEXT: AtomicUsize = AtomicUsize::new(0);
            let dir = std::env::temp_dir().join(format!(
                "bare_nemochonk_ref_{}_{}",
                std::process::id(),
                NEXT.fetch_add(1, AtomicOrdering::Relaxed)
            ));
            std::fs::create_dir_all(&dir).unwrap();
            std::fs::write(dir.join("params.json"), params.to_string()).unwrap();

            let mut b = Builder {
                rng: Rng(42),
                tensors: Vec::new(),
            };
            for block in parse_pattern(PATTERN.as_bytes()).unwrap() {
                let mixer = format!("layers.{}.", block.mixer);
                let next = format!("layers.{}.", block.mixer + 1);
                b.connection(&mixer, "attention");
                if block.gdp {
                    b.gdp(&mixer);
                } else {
                    b.dsa(&mixer);
                }
                match block.ffn {
                    FfnKind::None => {}
                    FfnKind::Dense => {
                        b.connection(&next, "ffn");
                        b.matrix(format!("{next}ffn.ffn.w1"), 96, DIM, true);
                        b.matrix(format!("{next}ffn.ffn.w2"), DIM, 96, true);
                    }
                    FfnKind::Moe => {
                        let ffn = if layout == Layout::Published {
                            &mixer
                        } else {
                            &next
                        };
                        let moe = if layout == Layout::FfnSublayer {
                            &next
                        } else {
                            &mixer
                        };
                        b.connection(ffn, "ffn");
                        b.vector(format!("{moe}shortcut_moe_reader.read_logit"), 3, 0.0, 2.0);
                        b.moe(moe);
                    }
                }
            }
            b.matrix("tok_embeddings".into(), VOCAB, DIM, false);
            b.matrix("output".into(), VOCAB, DIM, false);
            b.vector("norm.weight".into(), DIM, 1.0, 0.3);
            b.vector("wide_residual_readout.read_logit".into(), 3, 0.0, 2.0);
            for norm in [
                "mtp_norm",
                "mtp_norm_e",
                "mtp_norm_h",
                "mtp_layers.0.attention_norm",
                "mtp_layers.0.ffn_norm",
            ] {
                b.vector(format!("{norm}.weight"), DIM, 1.0, 0.3);
            }
            b.matrix("mtp_linear".into(), DIM, 2 * DIM, true);
            b.dsa("mtp_layers.0.");
            b.moe("mtp_layers.0.");
            b.write(&dir);
            Self(dir)
        }

        fn load(&self, opts: RefOptions) -> NemoChonkRefEngine {
            NemoChonkRefEngine::load(&self.0, opts).unwrap()
        }
    }

    impl Drop for TinyModel {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    const MTP: RefOptions = RefOptions {
        fp8_trunk: false,
        fp8_gdp: false,
        load_mtp: true,
    };
    const PROMPT: [u32; 11] = [1, 17, 95, 3, 3, 42, 8, 60, 0, 77, 21];

    fn bits(x: &[f32]) -> Vec<u32> {
        x.iter().map(|v| v.to_bits()).collect()
    }

    // --- End to end ---

    #[test]
    fn prefill_equals_step_by_step_decode() {
        let model = TinyModel::new(Layout::Published, &params());
        for fp8_trunk in [false, true] {
            let opts = RefOptions {
                fp8_trunk,
                fp8_gdp: false,
                load_mtp: false,
            };
            let mut whole = model.load(opts);
            let mut split = model.load(opts);
            let mut steps = model.load(opts);
            let expected = whole.prefill(&PROMPT).unwrap();
            assert_eq!(expected.len(), whole.vocab_size());
            assert!(expected.iter().all(|v| v.is_finite()));

            // The prompt is longer than topk = 4, so later tokens attend sparsely.
            split.prefill(&PROMPT[..6]).unwrap();
            let split_logits = split.prefill(&PROMPT[6..]).unwrap();
            let mut step_logits = Vec::new();
            for &token in &PROMPT {
                step_logits = steps.decode_step(token).unwrap();
            }
            assert_eq!(bits(&split_logits), bits(&expected));
            assert_eq!(bits(&step_logits), bits(&expected));
            assert_eq!(bits(steps.last_hidden()), bits(whole.last_hidden()));
            assert_eq!((whole.pos(), split.pos(), steps.pos()), (11, 11, 11));

            // And the states match: the next token agrees too.
            assert_eq!(
                bits(&whole.decode_step(5).unwrap()),
                bits(&steps.decode_step(5).unwrap())
            );
        }
    }

    #[test]
    fn prefill_crosses_chunks() {
        let model = TinyModel::new(Layout::Published, &params());
        let tokens: Vec<u32> = (0..PREFILL_CHUNK as u32 + 9).map(|i| i * 31 % 96).collect();
        let mut whole = model.load(RefOptions::default());
        let mut split = model.load(RefOptions::default());
        let expected = whole.prefill(&tokens).unwrap();
        split.prefill(&tokens[..100]).unwrap();
        assert_eq!(
            bits(&split.prefill(&tokens[100..]).unwrap()),
            bits(&expected)
        );
    }

    #[test]
    fn hidden_state_and_logits_are_consistent() {
        let model = TinyModel::new(Layout::Published, &params());
        let mut engine = model.load(RefOptions::default());
        assert!(engine.last_hidden().is_empty());
        let logits = engine.prefill(&PROMPT).unwrap();
        let hidden = engine.last_hidden().to_vec();
        assert_eq!(hidden.len(), DIM);
        assert!(
            hidden.iter().all(|&h| bf16_round(h) == h),
            "the hidden state is BF16"
        );
        let weights = engine.store.floats("output.weight", &[VOCAB, DIM]).unwrap();
        for (row, logit) in weights.as_chunks::<DIM>().0.iter().zip(&logits) {
            assert_eq!(dot(row, &hidden), *logit);
        }
    }

    #[test]
    fn reset_restores_the_initial_state() {
        let model = TinyModel::new(Layout::Published, &params());
        let mut engine = model.load(MTP);
        let first = engine.prefill(&PROMPT).unwrap();
        let hidden = engine.last_hidden().to_vec();
        let draft = engine.mtp_draft_step(4, &hidden).unwrap();
        engine.reset();
        assert_eq!(engine.pos(), 0);
        assert!(engine.last_hidden().is_empty());
        assert_eq!(bits(&engine.prefill(&PROMPT).unwrap()), bits(&first));
        assert_eq!(engine.mtp_draft_step(4, &hidden).unwrap(), draft);
    }

    #[test]
    fn every_moe_tensor_layout_loads_the_same_model() {
        let logits = [Layout::Published, Layout::Split, Layout::FfnSublayer].map(|layout| {
            let model = TinyModel::new(layout, &params());
            bits(&model.load(RefOptions::default()).prefill(&PROMPT).unwrap())
        });
        assert_eq!(logits[0], logits[1]);
        assert_eq!(logits[0], logits[2]);
    }

    #[test]
    fn sparse_selection_starts_past_topk() {
        let mut dense = params();
        dense["dsa"]["topk"] = json!(64);
        let sparse = TinyModel::new(Layout::Published, &params());
        let dense = TinyModel::new(Layout::Published, &dense);
        let run = |model: &TinyModel, n: usize| {
            bits(
                &model
                    .load(RefOptions::default())
                    .prefill(&PROMPT[..n])
                    .unwrap(),
            )
        };
        assert_eq!(run(&sparse, 4), run(&dense, 4), "all keys fit in topk");
        assert_ne!(run(&sparse, 11), run(&dense, 11));
    }

    #[test]
    fn sparse_attention_matches_a_manual_selection() {
        let model = TinyModel::new(Layout::Published, &params());
        let engine = model.load(RefOptions::default());
        let Mixer::Dsa(dsa) = &engine.blocks[2].mixer else {
            panic!("block 2 is sparse MQA")
        };
        let store = &engine.store;
        let tokens = 7;
        let x = Rng(3).vec(tokens * DIM, 1.0);
        let mut state = DsaState::default();
        let out = dsa.forward(store, &x, &mut state);
        assert_eq!(state.kv.len(), tokens * (2 * HEAD_DIM + 8));

        // Recompute the last token from the cache.
        let last = &x[(tokens - 1) * DIM..];
        let q_in = layer_norm(last, &dsa.q_norm.0, &dsa.q_norm.1, 1e-6);
        let index_q = dsa.wq_b.apply(store, &q_in);
        let index_w = dsa.weights_proj.apply(store, last);
        let mut scores = vec![0f32; tokens];
        for (j, score) in scores.iter_mut().enumerate() {
            let key: Vec<f32> = state.index[j * 16..(j + 1) * 16]
                .iter()
                .map(|&b| e4m3fn_to_f32(b))
                .collect();
            for h in 0..2 {
                let mut fp8 = [0u8; 16];
                let scale = quant_indexer_vec(&index_q[h * 16..(h + 1) * 16], &mut fp8);
                let head: Vec<f32> = fp8.iter().map(|&b| e4m3fn_to_f32(b)).collect();
                *score += index_w[h] * scale * (1.0 / 32f32.sqrt()) * dot(&head, &key).max(0.0);
            }
            *score *= state.index_scale[j];
        }
        let mut selected = top_k(&scores, 4);
        // The sums are order-independent, so a sorted selection agrees.
        selected.sort_unstable();
        let (keys, values) = dsa.cached_kv(&state);
        let q = dsa.wq.apply(store, last);
        let scale = 1.0 / (HEAD_DIM as f32).sqrt();
        let attended: Vec<f32> = q
            .as_chunks::<HEAD_DIM>()
            .0
            .iter()
            .flat_map(|q| attend(q, &keys, &values, &selected, scale))
            .collect();
        assert_eq!(
            bits(&out[(tokens - 1) * DIM..]),
            bits(&dsa.wo.apply(store, &attended))
        );
    }

    #[test]
    fn moe_block_reads_the_shortcut_before_the_mixer_writes() {
        let model = TinyModel::new(Layout::Published, &params());
        let engine = model.load(RefOptions::default());
        let (store, cfg, block) = (&engine.store, &engine.cfg, &engine.blocks[3]);
        let (
            Mixer::Gdp(gdp),
            Ffn::Moe {
                connection,
                shortcut,
                moe,
            },
        ) = (&block.mixer, &block.ffn)
        else {
            panic!("block 3 is GDP + MoE")
        };
        let before = Rng(9).vec(3 * DIM, 1.0);
        let mut streams = before.clone();
        block.forward(store, cfg, &mut streams, &mut block.new_state());

        let mixer_in = block.connection.read.apply(&before, cfg.eps);
        let mut middle = before.clone();
        let mixed = gdp.forward(store, &mixer_in, &mut gdp.new_state());
        block.connection.write(&mut middle, &mixed, 0.1);
        let shared = moe
            .shared
            .forward(store, &connection.read.apply(&middle, cfg.eps));
        let finish = |shortcut_streams: &[f32]| {
            let routed = moe.routed(store, &shortcut.apply(shortcut_streams, cfg.eps));
            let mut out = middle.clone();
            connection.write(&mut out, &add(&routed, &shared), 0.1);
            out
        };
        assert_eq!(bits(&streams), bits(&finish(&before)));
        assert_ne!(bits(&streams), bits(&finish(&middle)));
    }

    #[test]
    fn routed_experts_match_a_manual_sum() {
        let model = TinyModel::new(Layout::Published, &params());
        let engine = model.load(RefOptions::default());
        let Ffn::Moe { moe, .. } = &engine.blocks[2].ffn else {
            panic!("block 2 is MoE")
        };
        let store = &engine.store;
        let x = Rng(5).vec(DIM, 1.0);
        let input = moe.down.apply(store, &x);
        let routes = route(&moe.gate.apply_f32(store, &x), &moe.biases, 2, 3.16);
        assert!((routes.iter().map(|r| r.1).sum::<f32>() - 3.16).abs() < 1e-5);
        let mut sum = vec![0f32; 32];
        for (id, weight) in routes {
            // Decode the expert from its own tensors.
            let expert = |w: &str, rows: usize, cols: usize, x: &[f32]| -> Vec<f32> {
                let name = format!("layers.3.experts.{id}.{w}.weight");
                let (_, packed) = store.get(&name).unwrap();
                let (_, scales) = store.get(&format!("{name}_scale")).unwrap();
                (0..rows)
                    .map(|r| {
                        let mut row = vec![0f32; cols];
                        let (p, s) = (cols / 2, cols / 32);
                        dequant_mxfp4_row(
                            &packed.data[r * p..(r + 1) * p],
                            &scales.data[r * s..(r + 1) * s],
                            &mut row,
                        );
                        bf16_round(dot(&row, x))
                    })
                    .collect()
            };
            let h: Vec<f32> = expert("w1", 64, 32, &input)
                .iter()
                .map(|&h| clamped_relu2(h, 16.0))
                .collect();
            for (s, y) in sum.iter_mut().zip(expert("w2", 32, 64, &h)) {
                *s += weight * y;
            }
        }
        let sum: Vec<f32> = sum.into_iter().map(bf16_round).collect();
        let expected = moe.up.apply(store, &rms_norm(&sum, &moe.norm, 1e-5));
        assert_eq!(bits(&moe.routed(store, &x)), bits(&expected));
    }

    #[test]
    fn threads_do_not_change_a_projection() {
        let model = TinyModel::new(Layout::Published, &params());
        let engine = model.load(RefOptions::default());
        let matrix = &engine.output;
        let tokens = PARALLEL_MIN_WORK / (VOCAB * DIM) + 1;
        let x = Rng(11).vec(tokens * DIM, 1.0);
        let batched = matrix.apply_f32(&engine.store, &x);
        for (x, expected) in x
            .as_chunks::<DIM>()
            .0
            .iter()
            .zip(batched.as_chunks::<VOCAB>().0)
        {
            assert_eq!(bits(&matrix.apply_f32(&engine.store, x)), bits(expected));
        }
    }

    #[test]
    fn fp8_trunk_quantizes_only_scaled_weights() {
        let model = TinyModel::new(Layout::Published, &params());
        let plain = model.load(MTP);
        let fp8 = model.load(RefOptions {
            fp8_trunk: true,
            fp8_gdp: false,
            load_mtp: true,
        });
        let row = |engine: &NemoChonkRefEngine, m: &Matrix| {
            let mut out = vec![0f32; m.cols];
            m.row(&engine.store, 1, &mut out);
            out
        };
        let dense = |engine: &NemoChonkRefEngine| match &engine.blocks[0].ffn {
            Ffn::Dense { mlp, .. } => row(engine, &mlp.w1),
            _ => panic!("block 0 is dense"),
        };
        let (bf16, quantized) = (dense(&plain), dense(&fp8));
        let scales = plain
            .store
            .floats("layers.1.ffn.ffn.w1.qscale_weight", &[96, 2])
            .unwrap();
        for (i, (&w, &q)) in bf16.iter().zip(&quantized).enumerate() {
            let scale = scales[2 + i / 32];
            assert_eq!(q, e4m3fn_to_f32(f32_to_e4m3fn(w / scale)) * scale);
        }
        assert_ne!(bf16, quantized);
        assert!(matches!(
            fp8.mtp.as_ref().unwrap().linear.format,
            Format::Fp8(_)
        ));
        assert!(matches!(fp8.output.format, Format::Bf16));
        let Mixer::Gdp(gdp) = &fp8.blocks[0].mixer else {
            panic!("block 0 is GDP")
        };
        assert!(matches!(gdp.wq.format, Format::Bf16));
        let Mixer::Dsa(dsa) = &fp8.blocks[2].mixer else {
            panic!("block 2 is sparse MQA")
        };
        assert!(matches!(dsa.wq_b.format, Format::Fp8(_)));
        assert!(matches!(dsa.weights_proj.format, Format::Bf16));
    }

    #[test]
    fn mtp_chain_equals_manual_steps() {
        let model = TinyModel::new(Layout::Published, &params());
        let mut engine = model.load(MTP);
        let logits = engine.prefill(&PROMPT).unwrap();
        let hidden = engine.last_hidden().to_vec();
        let anchor = argmax(&logits);
        // Deeper than topk = 4, to reach sparse selection.
        let chain = engine.mtp_draft_chain(anchor, &hidden, 6).unwrap();
        assert_eq!(chain.len(), 6);
        assert_eq!(
            engine.mtp.as_ref().unwrap().state.kv.len(),
            6 * 4 * HEAD_DIM,
            "BF16 KV rows"
        );

        engine.mtp_reset();
        let (mut token, mut h) = (anchor, hidden.clone());
        for (drafted, expected) in &chain {
            let (logits, next) = engine.mtp_draft_step(token, &h).unwrap();
            assert_eq!(bits(&logits), bits(expected));
            assert_eq!(argmax(&logits), *drafted);
            (token, h) = (*drafted, next);
        }

        // The cache matters: the same input after other tokens differs.
        assert_ne!(
            engine.mtp_draft_step(anchor, &hidden).unwrap().0,
            chain[0].1
        );
        // Drafting leaves the target alone.
        let mut fresh = model.load(RefOptions::default());
        fresh.prefill(&PROMPT).unwrap();
        assert_eq!(engine.pos(), PROMPT.len());
        assert_eq!(
            bits(&engine.decode_step(9).unwrap()),
            bits(&fresh.decode_step(9).unwrap())
        );
    }

    #[test]
    fn mtp_step_matches_the_written_out_equations() {
        let model = TinyModel::new(Layout::Published, &params());
        let mut engine = model.load(MTP);
        let prev = Rng(13).vec(DIM, 1.0);
        let (logits, next) = engine.mtp_draft_step(7, &prev).unwrap();
        let (store, mtp) = (&engine.store, engine.mtp.as_ref().unwrap());
        let norm = |x: &[f32], name: &str| {
            rms_norm(
                x,
                &store.floats(&format!("{name}.weight"), &[DIM]).unwrap(),
                1e-5,
            )
        };
        // The embedding comes first in the projection's input.
        let mut input = norm(&engine.embed(7), "mtp_norm_e");
        input.extend(norm(&prev, "mtp_norm_h"));
        let x = mtp.linear.apply(store, &input);
        let attention_in = norm(&x, "mtp_layers.0.attention_norm");
        // With one cached token, attention returns its value for every head.
        let v = mtp.dsa.wv.apply(store, &attention_in);
        let attended = mtp.dsa.wo.apply(store, &v.repeat(HEADS));
        let sum = add(&x, &attended);
        let (routed, shared) = mtp.moe.forward(
            store,
            &norm(&x, "mtp_layers.0.shortcut_moe_pre_norm"),
            &norm(&sum, "mtp_layers.0.ffn_norm"),
        );
        let out: Vec<f32> = (0..DIM)
            .map(|i| bf16_round(sum[i]) + bf16_round(routed[i] + shared[i]))
            .collect();
        let hidden = norm(&out, "mtp_norm");
        assert_eq!(bits(&next), bits(&hidden));
        assert_eq!(
            bits(&logits),
            bits(&engine.output.apply_f32(store, &hidden))
        );
    }

    #[test]
    fn invalid_inputs_are_errors() {
        let model = TinyModel::new(Layout::Published, &params());
        let mut engine = model.load(RefOptions::default());
        assert!(engine.prefill(&[]).is_err());
        assert!(engine.prefill(&[1, VOCAB as u32]).is_err());
        assert_eq!(engine.pos(), 0, "a rejected prompt leaves no state");
        assert!(engine
            .mtp_draft_step(1, &[0.0; DIM])
            .unwrap_err()
            .contains("not loaded"));
        let mut engine = model.load(MTP);
        assert!(engine.mtp_draft_step(1, &[0.0; 3]).is_err());

        for (path, value) in [
            ("/ffn_type", json!("swiglu")),
            ("/moe/router_bias_space", json!("logit")),
            ("/mtp/norm_strategy", json!("eagle")),
            ("/gdp/decay/lower_bound", json!(-5.0)),
            ("/n_layers", json!(8)),
            ("/dim", json!(32)),
        ] {
            let mut params = params();
            *params.pointer_mut(path).unwrap() = value;
            std::fs::write(model.0.join("params.json"), params.to_string()).unwrap();
            assert!(NemoChonkRefEngine::load(&model.0, MTP).is_err(), "{path}");
        }
    }

    // --- Real checkpoint ---

    /// Compares with logits from another implementation and returns the steps that are
    /// outside tolerance:
    ///
    /// ```json
    /// {
    ///   "prompt": [1, 2, 3],
    ///   "prefill_logits": [0.0],
    ///   "decode": [{"token": 4, "logits": [0.0]}],
    ///   "mtp": [{"token": 5, "logits": [0.0], "prev_hidden": [0.0]}],
    ///   "max_abs_diff": 0.5,
    ///   "min_cosine": 0.999
    /// }
    /// ```
    ///
    /// `decode` and `mtp` are optional and run in order after the prefill, the
    /// drafter from an empty cache. Without `prev_hidden`, the first draft step
    /// reads the target's last hidden state and the others the previous step's.
    /// The thresholds are optional and default to the values above.
    fn compare_with_oracle(dir: &Path, oracle: &Value) -> Vec<String> {
        let floats = |v: &Value| -> Vec<f32> {
            let values = v.as_array().expect("an array of numbers");
            values
                .iter()
                .map(|v| v.as_f64().expect("a number") as f32)
                .collect()
        };
        let token = |v: &Value| u32::try_from(v.as_u64().expect("a token ID")).unwrap();
        let steps = |name: &str| oracle[name].as_array().cloned().unwrap_or_default();
        let max_abs = oracle["max_abs_diff"].as_f64().unwrap_or(0.5);
        let min_cosine = oracle["min_cosine"].as_f64().unwrap_or(0.999);

        let mut failures = Vec::new();
        let mut check = |label: String, actual: &[f32], expected: &Value| {
            let expected = floats(expected);
            assert_eq!(actual.len(), expected.len(), "{label}: logit count");
            let (mut worst, mut ab, mut aa, mut bb) = (0f64, 0f64, 0f64, 0f64);
            for (&a, &b) in actual.iter().zip(&expected) {
                let (a, b) = (a as f64, b as f64);
                assert!(a.is_finite() && b.is_finite(), "{label}: non-finite logit");
                worst = worst.max((a - b).abs());
                ab += a * b;
                aa += a * a;
                bb += b * b;
            }
            let cosine = ab / (aa * bb).sqrt();
            let (ours, theirs) = (argmax(actual), argmax(&expected));
            println!("{label}: max_abs={worst:.6} cosine={cosine:.8} argmax={ours}/{theirs}");
            // `contains` is false for a NaN cosine.
            if worst > max_abs || !(min_cosine..=2.0).contains(&cosine) || ours != theirs {
                failures.push(label);
            }
        };

        let drafts = steps("mtp");
        let opts = RefOptions {
            fp8_trunk: false,
            fp8_gdp: false,
            load_mtp: !drafts.is_empty(),
        };
        let mut engine = NemoChonkRefEngine::load(dir, opts).unwrap();
        let prompt: Vec<u32> = oracle["prompt"]
            .as_array()
            .expect("prompt")
            .iter()
            .map(token)
            .collect();
        check(
            "prefill".into(),
            &engine.prefill(&prompt).unwrap(),
            &oracle["prefill_logits"],
        );
        for (i, step) in steps("decode").iter().enumerate() {
            let logits = engine.decode_step(token(&step["token"])).unwrap();
            check(format!("decode {i}"), &logits, &step["logits"]);
        }
        let mut hidden = engine.last_hidden().to_vec();
        for (i, step) in drafts.iter().enumerate() {
            if !step["prev_hidden"].is_null() {
                hidden = floats(&step["prev_hidden"]);
            }
            let (logits, next) = engine
                .mtp_draft_step(token(&step["token"]), &hidden)
                .unwrap();
            check(format!("mtp {i}"), &logits, &step["logits"]);
            hidden = next;
        }
        failures
    }

    #[test]
    #[ignore = "needs NEMOCHONK_TEST_DIR and NEMOCHONK_ORACLE_JSON"]
    fn compare_with_oracle_json() {
        let var = |name: &str| std::env::var(name).unwrap_or_else(|_| panic!("set {name}"));
        let oracle = read_json(Path::new(&var("NEMOCHONK_ORACLE_JSON"))).unwrap();
        let failures = compare_with_oracle(Path::new(&var("NEMOCHONK_TEST_DIR")), &oracle);
        assert!(failures.is_empty(), "outside tolerance: {failures:?}");
    }

    #[test]
    fn oracle_comparison_reports_only_wrong_steps() {
        let model = TinyModel::new(Layout::Published, &params());
        let mut engine = model.load(MTP);
        let prefill = engine.prefill(&PROMPT).unwrap();
        let decode = engine.decode_step(5).unwrap();
        let hidden = engine.last_hidden().to_vec();
        let (first, next) = engine.mtp_draft_step(6, &hidden).unwrap();
        let (second, _) = engine.mtp_draft_step(7, &next).unwrap();
        let mut oracle = json!({
            "prompt": PROMPT, "prefill_logits": prefill,
            "decode": [{"token": 5, "logits": decode}],
            "mtp": [{"token": 6, "logits": first}, {"token": 7, "logits": second, "prev_hidden": next}],
            "max_abs_diff": 0.0,
        });
        assert!(compare_with_oracle(&model.0, &oracle).is_empty());
        oracle["decode"][0]["logits"][3] = json!(100.0);
        oracle["mtp"][1]["token"] = json!(8);
        assert_eq!(
            compare_with_oracle(&model.0, &oracle),
            ["decode 0", "mtp 1"]
        );
    }
}
