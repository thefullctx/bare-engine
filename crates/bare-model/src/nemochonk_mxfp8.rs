//! Load-time MXFP8 conversion for NemoChonk trunk weights that ship a
//! `qscale_weight`, plus the Blackwell 128×4 MMA scale swizzle.
//!
//! Weight quantization matches Mistral `quantize_weight_to_mxfp8` /
//! `dequantize_fp8_weight_to_bf16`: each 1×32 block is divided by its positive
//! power-of-two FP32 scale, clamped to ±448, and stored as E4M3FN with a UE8M0
//! exponent. Dynamic activation quantization follows the OCP MX upward-pow2
//! E8M0 rule used by the fused RMSNorm store.

use std::thread;

use crate::nemochonk_config::{NemoChonkConfig, NemoChonkFfnKind, NemoChonkMixerKind};
use crate::nemochonk_ref::{bf16_round, e4m3fn_to_f32, f32_to_e4m3fn, ue8m0_to_f32};

const MX_BLOCK: usize = 32;
const FP8_MAX: f32 = 448.0;
const MMA_TILE_ROWS: usize = 128;
const MMA_TILE_BLOCKS: usize = 4;
/// Multiply-adds below which threads cost more than they save.
const PARALLEL_MIN_WORK: usize = 1 << 18;

/// Host-side MXFP8 matrix: row-major E4M3FN values and UE8M0 block scales.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MxFp8MatrixHost {
    pub rows: usize,
    pub cols: usize,
    /// Row-major FP8 E4M3FN bytes, `rows * cols`.
    pub data: Vec<u8>,
    /// Row-major UE8M0 exponent bytes, `rows * (cols / 32)`.
    pub scales_ue8m0: Vec<u8>,
}

/// Converts positive power-of-two FP32 MXFP8 scales into UE8M0 exponents.
///
/// A legal scale has sign 0, mantissa 0, and biased exponent in `1..=254`.
pub fn mxfp8_scale_exponents(scale_f32: &[f32]) -> Result<Vec<u8>, String> {
    let mut out = Vec::with_capacity(scale_f32.len());
    for (i, &scale) in scale_f32.iter().enumerate() {
        out.push(scale_to_ue8m0(scale).map_err(|e| format!("scale[{i}]: {e}"))?);
    }
    Ok(out)
}

/// Quantizes a BF16 `[rows, cols]` weight with its FP32 `[rows, cols/32]` scales.
pub fn quantize_bf16_weight_to_mxfp8(
    weight_bf16_bytes: &[u8],
    rows: usize,
    cols: usize,
    qscale_f32_bytes: &[u8],
) -> Result<MxFp8MatrixHost, String> {
    let blocks = mxfp8_block_count(cols)?;
    let elems = checked_elems(rows, cols)?;
    let scale_elems = checked_elems(rows, blocks)?;
    if weight_bf16_bytes.len() != elems.saturating_mul(2) {
        return Err(format!(
            "BF16 weight bytes {} != rows*cols*2 {}",
            weight_bf16_bytes.len(),
            elems.saturating_mul(2)
        ));
    }
    if qscale_f32_bytes.len() != scale_elems.saturating_mul(4) {
        return Err(format!(
            "qscale_weight bytes {} != rows*(cols/32)*4 {}",
            qscale_f32_bytes.len(),
            scale_elems.saturating_mul(4)
        ));
    }

    let scales_f32 = f32s_from_le_bytes(qscale_f32_bytes);
    let scales_ue8m0 = mxfp8_scale_exponents(&scales_f32)?;
    let mut data = vec![0u8; elems];
    if rows != 0 && cols != 0 {
        quantize_weight_rows(
            weight_bf16_bytes,
            &scales_ue8m0,
            &mut data,
            rows,
            cols,
            blocks,
        );
    }
    Ok(MxFp8MatrixHost {
        rows,
        cols,
        data,
        scales_ue8m0,
    })
}

/// Dequantizes MXFP8 to BF16 (`u16` bits), matching `dequantize_fp8_weight_to_bf16`.
pub fn dequantize_mxfp8_to_bf16(mat: &MxFp8MatrixHost) -> Vec<u16> {
    let blocks = mat.cols / MX_BLOCK;
    let mut out = vec![0u16; mat.rows.saturating_mul(mat.cols)];
    if !mat.cols.is_multiple_of(MX_BLOCK)
        || mat.data.len() != mat.rows.saturating_mul(mat.cols)
        || mat.scales_ue8m0.len() != mat.rows.saturating_mul(blocks)
    {
        return out;
    }
    if mat.rows != 0 && mat.cols != 0 {
        dequantize_matrix(mat, blocks, &mut out);
    }
    out
}

/// Packs linear `(rows, blocks)` UE8M0 scales into the Blackwell F8_128x4 layout
/// `(ceil(rows/128), ceil(blocks/4), 32, 4, 4)`, zero-padding partial tiles.
pub fn pack_scales_for_sm121_mma(
    scales_ue8m0: &[u8],
    rows: usize,
    blocks: usize,
) -> Result<Vec<u8>, String> {
    let expected = checked_elems(rows, blocks)?;
    if scales_ue8m0.len() != expected {
        return Err(format!(
            "UE8M0 scales length {} != rows*blocks {expected}",
            scales_ue8m0.len()
        ));
    }
    let row_tiles = rows.div_ceil(MMA_TILE_ROWS);
    let block_tiles = blocks.div_ceil(MMA_TILE_BLOCKS);
    let packed_len = row_tiles
        .checked_mul(block_tiles)
        .and_then(|n| n.checked_mul(MMA_TILE_ROWS * MMA_TILE_BLOCKS))
        .ok_or_else(|| "packed MMA scale size overflow".to_string())?;
    let mut packed = vec![0u8; packed_len];
    for row in 0..rows {
        for block in 0..blocks {
            packed[mma_scale_offset(row, block, block_tiles)] = scales_ue8m0[row * blocks + block];
        }
    }
    Ok(packed)
}

/// Inverse of [`pack_scales_for_sm121_mma`]: recovers the linear `(rows, blocks)` scales.
pub fn unpack_scales_from_sm121_mma(
    packed: &[u8],
    rows: usize,
    blocks: usize,
) -> Result<Vec<u8>, String> {
    let row_tiles = rows.div_ceil(MMA_TILE_ROWS);
    let block_tiles = blocks.div_ceil(MMA_TILE_BLOCKS);
    let packed_len = row_tiles
        .checked_mul(block_tiles)
        .and_then(|n| n.checked_mul(MMA_TILE_ROWS * MMA_TILE_BLOCKS))
        .ok_or_else(|| "packed MMA scale size overflow".to_string())?;
    if packed.len() != packed_len {
        return Err(format!(
            "packed MMA scales length {} != {packed_len}",
            packed.len()
        ));
    }
    let mut linear = vec![0u8; checked_elems(rows, blocks)?];
    for row in 0..rows {
        for block in 0..blocks {
            linear[row * blocks + block] = packed[mma_scale_offset(row, block, block_tiles)];
        }
    }
    Ok(linear)
}

/// Dynamic per-32-element MXFP8 quantization of BF16 activations.
pub fn quantize_activations_mxfp8_dynamic(
    x_bf16: &[u16],
    rows: usize,
    cols: usize,
) -> Result<MxFp8MatrixHost, String> {
    let blocks = mxfp8_block_count(cols)?;
    let elems = checked_elems(rows, cols)?;
    if x_bf16.len() != elems {
        return Err(format!(
            "BF16 activation length {} != rows*cols {elems}",
            x_bf16.len()
        ));
    }
    let mut data = vec![0u8; elems];
    let mut scales_ue8m0 = vec![0u8; checked_elems(rows, blocks)?];
    if rows != 0 && cols != 0 {
        for_each_activation_row(&mut data, &mut scales_ue8m0, x_bf16, cols, blocks, elems);
    }
    Ok(MxFp8MatrixHost {
        rows,
        cols,
        data,
        scales_ue8m0,
    })
}

/// Quantizes a BF16 `[rows, cols]` weight with dynamic 1×32 upward-pow2 UE8M0 scales.
///
/// GDP projections ship without `qscale_weight`; `--fp8-gdp` uses this converter.
pub fn quantize_bf16_weight_to_mxfp8_dynamic(
    weight_bf16_bytes: &[u8],
    rows: usize,
    cols: usize,
) -> Result<MxFp8MatrixHost, String> {
    mxfp8_block_count(cols)?;
    let elems = checked_elems(rows, cols)?;
    if weight_bf16_bytes.len() != elems.saturating_mul(2) {
        return Err(format!(
            "BF16 weight bytes {} != rows*cols*2 {}",
            weight_bf16_bytes.len(),
            elems.saturating_mul(2)
        ));
    }
    let mut x_bf16 = vec![0u16; elems];
    for (dst, chunk) in x_bf16.iter_mut().zip(weight_bf16_bytes.as_chunks::<2>().0) {
        *dst = u16::from_le_bytes(*chunk);
    }
    quantize_activations_mxfp8_dynamic(&x_bf16, rows, cols)
}

/// BF16 vs MXFP8 resident bytes of every GDP `proj` and `wo` matrix.
///
/// `proj` is the fused `[wq | wk | wv | wo_gate | w_decay | w_beta]` matrix of shape
/// `[gdp_proj, dim]`; `wo` is `[dim, gdp_out]`. Embeddings, the LM head, routers,
/// conv1d taps and norms stay in BF16/FP32 and are omitted. Returns
/// `(bf16_bytes, mxfp8_bytes)` with one UE8M0 byte per 32 MXFP8 columns.
pub fn estimate_mxfp8_gdp_savings(cfg: &NemoChonkConfig) -> (u64, u64) {
    let mut bf16 = 0u64;
    let mut mxfp8 = 0u64;
    let dim = cfg.dim;
    let gdp_proj = cfg.gdp_q_dim()
        + cfg.gdp_k_dim()
        + cfg.gdp_v_dim()
        + cfg.gdp_out_dim()
        + cfg.gdp.n_v_heads
        + cfg.gdp.n_v_heads.saturating_mul(cfg.gdp.num_householder);
    let gdp_out = cfg.gdp_out_dim();
    for block in &cfg.blocks {
        if block.mixer == NemoChonkMixerKind::Gdp {
            add_scaled_matrix(gdp_proj, dim, &mut bf16, &mut mxfp8);
            add_scaled_matrix(dim, gdp_out, &mut bf16, &mut mxfp8);
        }
    }
    (bf16, mxfp8)
}

/// BF16 vs MXFP8 resident bytes of every trunk matrix that ships `qscale_weight`.
///
/// Returns `(bf16_scaled_bytes, mxfp8_scaled_bytes)`. MXFP8 counts E4M3FN values
/// plus one UE8M0 byte per 32 columns. MTP scaled matrices are included when the
/// config carries an MTP section.
pub fn estimate_mxfp8_trunk_savings(cfg: &NemoChonkConfig) -> (u64, u64) {
    let mut bf16 = 0u64;
    let mut mxfp8 = 0u64;
    let dim = cfg.dim;
    for block in &cfg.blocks {
        if block.mixer == NemoChonkMixerKind::Dsa {
            add_dsa_scaled(
                dim,
                cfg.n_heads,
                cfg.n_kv_heads,
                cfg.head_dim,
                &cfg.dsa,
                &mut bf16,
                &mut mxfp8,
            );
        }
        match block.ffn {
            NemoChonkFfnKind::Dense => {
                add_scaled_matrix(cfg.hidden_dim, dim, &mut bf16, &mut mxfp8);
                add_scaled_matrix(dim, cfg.hidden_dim, &mut bf16, &mut mxfp8);
            }
            NemoChonkFfnKind::Moe => {
                add_shared_scaled(cfg, dim, &mut bf16, &mut mxfp8);
            }
            NemoChonkFfnKind::None => {}
        }
    }
    if let Some(mtp) = &cfg.mtp {
        add_scaled_matrix(dim, dim.saturating_mul(2), &mut bf16, &mut mxfp8);
        let dsa = mtp.dsa.as_ref().unwrap_or(&cfg.dsa);
        add_dsa_scaled(
            dim,
            cfg.n_heads,
            cfg.n_kv_heads,
            cfg.head_dim,
            dsa,
            &mut bf16,
            &mut mxfp8,
        );
        if mtp.is_moe {
            add_shared_scaled(cfg, dim, &mut bf16, &mut mxfp8);
        }
    }
    (bf16, mxfp8)
}

fn add_dsa_scaled(
    dim: usize,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    dsa: &crate::nemochonk_config::NemoChonkDsaConfig,
    bf16: &mut u64,
    mxfp8: &mut u64,
) {
    let q = n_heads.saturating_mul(head_dim);
    let kv = n_kv_heads.saturating_mul(head_dim);
    let iq = dsa.n_heads.saturating_mul(dsa.head_dim);
    add_scaled_matrix(q, dim, bf16, mxfp8);
    add_scaled_matrix(kv, dim, bf16, mxfp8);
    add_scaled_matrix(kv, dim, bf16, mxfp8);
    add_scaled_matrix(dim, q, bf16, mxfp8);
    add_scaled_matrix(iq, dim, bf16, mxfp8);
}

fn add_shared_scaled(cfg: &NemoChonkConfig, dim: usize, bf16: &mut u64, mxfp8: &mut u64) {
    let hidden = cfg.moe.expert_hidden_dim;
    add_scaled_matrix(hidden, dim, bf16, mxfp8);
    add_scaled_matrix(dim, hidden, bf16, mxfp8);
}

fn add_scaled_matrix(rows: usize, cols: usize, bf16: &mut u64, mxfp8: &mut u64) {
    if !cols.is_multiple_of(MX_BLOCK) {
        return;
    }
    let elems = (rows as u64).saturating_mul(cols as u64);
    *bf16 = bf16.saturating_add(elems.saturating_mul(2));
    *mxfp8 = mxfp8.saturating_add(elems.saturating_add(elems / MX_BLOCK as u64));
}

fn mxfp8_block_count(cols: usize) -> Result<usize, String> {
    if !cols.is_multiple_of(MX_BLOCK) {
        return Err(format!("cols {cols} is not a multiple of {MX_BLOCK}"));
    }
    Ok(cols / MX_BLOCK)
}

fn checked_elems(rows: usize, cols: usize) -> Result<usize, String> {
    rows.checked_mul(cols)
        .ok_or_else(|| format!("matrix size overflow: {rows}*{cols}"))
}

fn scale_to_ue8m0(scale: f32) -> Result<u8, String> {
    let bits = scale.to_bits();
    if bits & 0x807F_FFFF != 0 {
        return Err(format!(
            "MXFP8 weight scales must be positive powers of 2, got {scale}"
        ));
    }
    let exp = (bits >> 23) & 0xFF;
    if !(1..=254).contains(&exp) {
        return Err(format!(
            "MXFP8 scale exponent out of E8M0 range, got {scale}"
        ));
    }
    Ok(exp as u8)
}

fn f32s_from_le_bytes(bytes: &[u8]) -> Vec<f32> {
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes(*c))
        .collect()
}

fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

fn f32_to_bf16_bits(x: f32) -> u16 {
    (bf16_round(x).to_bits() >> 16) as u16
}

fn quantize_weight_rows(
    weight_bf16_bytes: &[u8],
    scales_ue8m0: &[u8],
    data: &mut [u8],
    rows: usize,
    cols: usize,
    blocks: usize,
) {
    let threads = thread_count(rows, data.len());
    if threads <= 1 {
        for row in 0..rows {
            quantize_weight_row(
                &weight_bf16_bytes[row * cols * 2..(row + 1) * cols * 2],
                &scales_ue8m0[row * blocks..(row + 1) * blocks],
                &mut data[row * cols..(row + 1) * cols],
            );
        }
        return;
    }
    let per_thread = rows.div_ceil(threads);
    thread::scope(|scope| {
        for (t, part) in data.chunks_mut(per_thread * cols).enumerate() {
            scope.spawn(move || {
                for (i, data_row) in part.chunks_exact_mut(cols).enumerate() {
                    let row = t * per_thread + i;
                    quantize_weight_row(
                        &weight_bf16_bytes[row * cols * 2..(row + 1) * cols * 2],
                        &scales_ue8m0[row * blocks..(row + 1) * blocks],
                        data_row,
                    );
                }
            });
        }
    });
}

fn quantize_weight_row(weight_row: &[u8], scale_row: &[u8], data_row: &mut [u8]) {
    for (block, &e8m0) in scale_row.iter().enumerate() {
        let scale = ue8m0_to_f32(e8m0);
        let inv_s = 1.0 / scale;
        let col0 = block * MX_BLOCK;
        for i in 0..MX_BLOCK {
            let off = (col0 + i) * 2;
            let w = bf16_to_f32(u16::from_le_bytes([weight_row[off], weight_row[off + 1]]));
            data_row[col0 + i] = f32_to_e4m3fn((w * inv_s).clamp(-FP8_MAX, FP8_MAX));
        }
    }
}

fn dequantize_matrix(mat: &MxFp8MatrixHost, blocks: usize, out: &mut [u16]) {
    let rows = mat.rows;
    let cols = mat.cols;
    let threads = thread_count(rows, out.len());
    if threads <= 1 {
        for row in 0..rows {
            dequantize_one_row(mat, blocks, row, &mut out[row * cols..(row + 1) * cols]);
        }
        return;
    }
    let per_thread = rows.div_ceil(threads);
    thread::scope(|scope| {
        for (t, part) in out.chunks_mut(per_thread * cols).enumerate() {
            let mat = &mat;
            scope.spawn(move || {
                for (i, out_row) in part.chunks_exact_mut(cols).enumerate() {
                    dequantize_one_row(mat, blocks, t * per_thread + i, out_row);
                }
            });
        }
    });
}

fn dequantize_one_row(mat: &MxFp8MatrixHost, blocks: usize, row: usize, out_row: &mut [u16]) {
    let data_row = &mat.data[row * mat.cols..(row + 1) * mat.cols];
    let scale_row = &mat.scales_ue8m0[row * blocks..(row + 1) * blocks];
    for (block, &e8m0) in scale_row.iter().enumerate() {
        let scale = ue8m0_to_f32(e8m0);
        let col0 = block * MX_BLOCK;
        for i in 0..MX_BLOCK {
            let q = e4m3fn_to_f32(data_row[col0 + i]);
            out_row[col0 + i] = f32_to_bf16_bits(q * scale);
        }
    }
}

/// OCP MX / wide-residual E8M0: upward power of two, with the subnormal half-step.
fn e8m0_from_amax(amax: f32) -> u8 {
    let bits = (amax / FP8_MAX).to_bits();
    let mant = bits & 0x007F_FFFF;
    let exp = (bits >> 23) & 0xFF;
    let round_up = mant != 0 && (exp != 0 || mant > 0x0040_0000);
    (exp + u32::from(round_up)).min(254) as u8
}

fn quantize_activation_row(x_row: &[u16], data_row: &mut [u8], scale_row: &mut [u8]) {
    for (block, scale_out) in scale_row.iter_mut().enumerate() {
        let col0 = block * MX_BLOCK;
        let mut amax = 0.0f32;
        for i in 0..MX_BLOCK {
            amax = amax.max(bf16_to_f32(x_row[col0 + i]).abs());
        }
        let e8m0 = e8m0_from_amax(amax);
        *scale_out = e8m0;
        let scale = ue8m0_to_f32(e8m0);
        let inv_s = 1.0 / scale;
        for i in 0..MX_BLOCK {
            let x = bf16_to_f32(x_row[col0 + i]);
            data_row[col0 + i] = f32_to_e4m3fn((x * inv_s).clamp(-FP8_MAX, FP8_MAX));
        }
    }
}

fn for_each_activation_row(
    data: &mut [u8],
    scales: &mut [u8],
    x_bf16: &[u16],
    cols: usize,
    blocks: usize,
    work: usize,
) {
    let rows = data.len().checked_div(cols).unwrap_or(0);
    let threads = thread_count(rows, work);
    if threads <= 1 {
        for row in 0..rows {
            quantize_activation_row(
                &x_bf16[row * cols..(row + 1) * cols],
                &mut data[row * cols..(row + 1) * cols],
                &mut scales[row * blocks..(row + 1) * blocks],
            );
        }
        return;
    }
    let per_thread = rows.div_ceil(threads);
    thread::scope(|scope| {
        for (t, (data_part, scale_part)) in data
            .chunks_mut(per_thread * cols)
            .zip(scales.chunks_mut(per_thread * blocks))
            .enumerate()
        {
            scope.spawn(move || {
                for ((x_row, data_row), scale_row) in x_bf16[t * per_thread * cols..]
                    .chunks_exact(cols)
                    .zip(data_part.chunks_exact_mut(cols))
                    .zip(scale_part.chunks_exact_mut(blocks))
                {
                    quantize_activation_row(x_row, data_row, scale_row);
                }
            });
        }
    });
}

fn thread_count(rows: usize, work: usize) -> usize {
    if rows == 0 || work < PARALLEL_MIN_WORK {
        1
    } else {
        thread::available_parallelism()
            .map_or(1, |n| n.get())
            .min(rows)
    }
}

/// Offset of `(row, block)` in the F8_128x4 packed layout
/// `(row_tiles, block_tiles, 32, 4, 4)`.
fn mma_scale_offset(row: usize, block: usize, block_tiles: usize) -> usize {
    let tile_m = row / MMA_TILE_ROWS;
    let tile_k = block / MMA_TILE_BLOCKS;
    let r = row % MMA_TILE_ROWS;
    let i4 = r / 32;
    let i32 = r % 32;
    let i_k = block % MMA_TILE_BLOCKS;
    ((((tile_m * block_tiles + tile_k) * 32 + i32) * 4 + i4) * 4) + i_k
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::nemochonk_config::NemoChonkConfig;
    use crate::nemochonk_ref::{e4m3fn_to_f32, f32_to_e4m3fn};
    use crate::safetensors::{DType, SafetensorsArchive};
    use std::path::Path;

    fn f32_bytes(values: &[f32]) -> Vec<u8> {
        values.iter().flat_map(|v| v.to_le_bytes()).collect()
    }

    fn bf16_bytes(values: &[u16]) -> Vec<u8> {
        values.iter().flat_map(|v| v.to_le_bytes()).collect()
    }

    fn f32_to_bf16(x: f32) -> u16 {
        f32_to_bf16_bits(x)
    }

    struct Lcg(u64);
    impl Lcg {
        fn next_u32(&mut self) -> u32 {
            self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1);
            (self.0 >> 32) as u32
        }
        fn bf16_weight(&mut self) -> u16 {
            // Uniform in [-1, 1), already BF16-valued.
            let u = (self.next_u32() >> 8) as f32 / (1u32 << 24) as f32;
            f32_to_bf16(u * 2.0 - 1.0)
        }
    }

    #[test]
    fn scale_exponents_accept_positive_powers_of_two() {
        let scales = [
            1.0f32,
            2.0,
            0.5,
            2f32.powi(-20),
            2f32.powi(20),
            2f32.powi(-126),
        ];
        let exp = mxfp8_scale_exponents(&scales).unwrap();
        assert_eq!(
            exp,
            scales
                .iter()
                .map(|s| ((s.to_bits() >> 23) & 0xFF) as u8)
                .collect::<Vec<_>>()
        );
        for (e, s) in exp.iter().zip(scales) {
            assert_eq!(ue8m0_to_f32(*e), s);
        }
    }

    #[test]
    fn scale_exponents_reject_illegal_values() {
        for bad in [
            -1.0f32,
            -2.0,
            0.0,
            -0.0,
            1.5,
            3.0,
            f32::NAN,
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::from_bits(1), // smallest subnormal
            2f32.powi(-127),   // UE8M0 e=0 is reserved; weight scales start at e=1
        ] {
            let err = mxfp8_scale_exponents(&[bad]).unwrap_err();
            assert!(
                err.contains("powers of 2") || err.contains("E8M0"),
                "unexpected error for {bad}: {err}"
            );
        }
    }

    #[test]
    fn quantize_rejects_shape_mismatches() {
        let w = vec![0u8; 2 * 32 * 2];
        let s = f32_bytes(&[1.0; 2]);
        assert!(quantize_bf16_weight_to_mxfp8(&w, 2, 31, &s).is_err());
        assert!(quantize_bf16_weight_to_mxfp8(&w[..10], 2, 32, &s).is_err());
        assert!(quantize_bf16_weight_to_mxfp8(&w, 2, 32, &s[..4]).is_err());
    }

    #[test]
    fn e4m3_representable_values_round_trip_exactly() {
        // scale = 1, values that E4M3FN represents exactly and that are BF16.
        let codes: Vec<u8> = (0u8..=0x7E).filter(|c| c & 0x7F != 0x7F).collect();
        let mut weights = Vec::new();
        for &c in &codes {
            weights.push(f32_to_bf16(e4m3fn_to_f32(c)));
            weights.push(f32_to_bf16(-e4m3fn_to_f32(c)));
        }
        while !weights.len().is_multiple_of(32) {
            weights.push(0);
        }
        let rows = 1;
        let cols = weights.len();
        let scales = vec![1.0f32; cols / 32];
        let mat =
            quantize_bf16_weight_to_mxfp8(&bf16_bytes(&weights), rows, cols, &f32_bytes(&scales))
                .unwrap();
        let deq = dequantize_mxfp8_to_bf16(&mat);
        assert_eq!(deq, weights);
        for (i, (&w, &q)) in weights.iter().zip(&mat.data).enumerate() {
            let orig = bf16_to_f32(w);
            if orig == 0.0 {
                continue;
            }
            assert_eq!(e4m3fn_to_f32(q), orig, "index {i}");
        }
    }

    #[test]
    fn random_bf16_roundtrip_relative_error_below_seven_percent() {
        let rows = 8;
        let cols = 64;
        let mut rng = Lcg(0xC0FFEE);
        let weights: Vec<u16> = (0..rows * cols)
            .map(|_| {
                // Keep |w| away from zero so E4M3 relative error is meaningful.
                let mut v = rng.bf16_weight();
                if bf16_to_f32(v).abs() < 0.25 {
                    v = f32_to_bf16(0.25f32.copysign(bf16_to_f32(v) + 0.25));
                }
                v
            })
            .collect();
        let mut scales = Vec::new();
        for row in 0..rows {
            for block in 0..cols / 32 {
                let mut amax = 0.0f32;
                for i in 0..32 {
                    amax = amax.max(bf16_to_f32(weights[row * cols + block * 32 + i]).abs());
                }
                let raw = amax / FP8_MAX;
                let bits = raw.to_bits();
                let ceil = if bits & 0x007F_FFFF == 0 {
                    raw
                } else {
                    f32::from_bits((bits + 0x007F_FFFF) & 0x7F80_0000)
                };
                scales.push(ceil.max(2f32.powi(-20)));
            }
        }
        let mat =
            quantize_bf16_weight_to_mxfp8(&bf16_bytes(&weights), rows, cols, &f32_bytes(&scales))
                .unwrap();
        let deq = dequantize_mxfp8_to_bf16(&mat);
        let mut max_rel = 0.0f32;
        for (i, (&w, &d)) in weights.iter().zip(&deq).enumerate() {
            let orig = bf16_to_f32(w);
            let got = bf16_to_f32(d);
            let rel = (got - orig).abs() / orig.abs();
            max_rel = max_rel.max(rel);
            assert!(rel < 0.07, "index {i}: orig={orig} deq={got} rel={rel}");
        }
        assert!(max_rel < 0.07);
        assert!(max_rel > 0.0, "random weights should not all be exact");
    }

    #[test]
    fn matches_nemochonk_ref_fp8_trunk_dequant() {
        let rows = 4;
        let cols = 64;
        let mut rng = Lcg(7);
        let weights: Vec<u16> = (0..rows * cols).map(|_| rng.bf16_weight()).collect();
        let mut scales = Vec::new();
        for row in 0..rows {
            for block in 0..cols / 32 {
                let mut amax = 0.0f32;
                for i in 0..32 {
                    amax = amax.max(bf16_to_f32(weights[row * cols + block * 32 + i]).abs());
                }
                let s = crate::nemochonk_ref::ceil_pow2_f32(amax / FP8_MAX).max(2f32.powi(-20));
                scales.push(s);
            }
        }
        let mat =
            quantize_bf16_weight_to_mxfp8(&bf16_bytes(&weights), rows, cols, &f32_bytes(&scales))
                .unwrap();
        let deq = dequantize_mxfp8_to_bf16(&mat);
        for row in 0..rows {
            for col in 0..cols {
                let w = bf16_to_f32(weights[row * cols + col]);
                let scale = scales[row * (cols / 32) + col / 32];
                let q = f32_to_e4m3fn((w / scale).clamp(-FP8_MAX, FP8_MAX));
                let ref_deq = e4m3fn_to_f32(q) * scale;
                assert_eq!(mat.data[row * cols + col], q, "fp8 code ({row},{col})");
                let our = bf16_to_f32(deq[row * cols + col]);
                assert_eq!(our, bf16_round(ref_deq), "dequant ({row},{col})");
            }
        }
    }

    #[test]
    fn matches_synth_checkpoint_fp8_trunk_when_present() {
        let dir = Path::new("/tmp/nemochonk-synth");
        let shard = dir.join("consolidated-00001-of-00001.safetensors");
        if !shard.is_file() {
            return;
        }
        let archive = SafetensorsArchive::open(&shard).unwrap();
        let weight = archive.get("layers.1.ffn.ffn.w1.weight").unwrap();
        let scale = archive.get("layers.1.ffn.ffn.w1.qscale_weight").unwrap();
        weight.expect_dtype(DType::BF16).unwrap();
        scale.expect_dtype(DType::F32).unwrap();
        let rows = weight.meta.shape[0];
        let cols = weight.meta.shape[1];
        let mat = quantize_bf16_weight_to_mxfp8(weight.data, rows, cols, scale.data).unwrap();
        let scales = f32s_from_le_bytes(scale.data);
        let deq = dequantize_mxfp8_to_bf16(&mat);
        for row in 0..rows {
            for col in 0..cols {
                let off = (row * cols + col) * 2;
                let w = bf16_to_f32(u16::from_le_bytes([weight.data[off], weight.data[off + 1]]));
                let s = scales[row * (cols / 32) + col / 32];
                let q = f32_to_e4m3fn((w / s).clamp(-FP8_MAX, FP8_MAX));
                assert_eq!(mat.data[row * cols + col], q);
                let ref_deq = e4m3fn_to_f32(q) * s;
                let our = bf16_to_f32(deq[row * cols + col]);
                assert_eq!(our, bf16_round(ref_deq));
            }
        }
    }

    fn pack_roundtrip(rows: usize, blocks: usize) {
        let mut scales = vec![0u8; rows * blocks];
        for (i, s) in scales.iter_mut().enumerate() {
            *s = (i as u8).wrapping_mul(17).wrapping_add(3);
        }
        let packed = pack_scales_for_sm121_mma(&scales, rows, blocks).unwrap();
        let row_tiles = rows.div_ceil(128);
        let block_tiles = blocks.div_ceil(4);
        assert_eq!(packed.len(), row_tiles * block_tiles * 128 * 4);
        let unpacked = unpack_scales_from_sm121_mma(&packed, rows, blocks).unwrap();
        assert_eq!(unpacked, scales);
        // Padding stays zero: a scale that never appears in the linear tensor.
        if !rows.is_multiple_of(128) || !blocks.is_multiple_of(4) {
            let live: std::collections::HashSet<usize> = (0..rows)
                .flat_map(|r| (0..blocks).map(move |b| mma_scale_offset(r, b, block_tiles)))
                .collect();
            for (i, &v) in packed.iter().enumerate() {
                if !live.contains(&i) {
                    assert_eq!(v, 0, "padding byte {i} was {v}");
                }
            }
        }
    }

    #[test]
    fn mma_scale_swizzle_roundtrip_aligned_and_unaligned() {
        pack_roundtrip(128, 4);
        pack_roundtrip(256, 8);
        pack_roundtrip(1, 1);
        pack_roundtrip(127, 5);
        pack_roundtrip(129, 3);
        pack_roundtrip(130, 7);
        pack_roundtrip(0, 4);
        pack_roundtrip(8, 0);
    }

    #[test]
    fn mma_scale_swizzle_matches_f8_128x4_layout() {
        // Distinct markers so a transposed inner layout cannot round-trip by accident
        // against a wrong unpack that happens to invert itself.
        let rows = 128;
        let blocks = 4;
        let mut scales = vec![0u8; rows * blocks];
        for r in 0..rows {
            for b in 0..blocks {
                scales[r * blocks + b] = ((r % 32) as u8) ^ ((r / 32) as u8) ^ (b as u8) ^ 0xA5;
            }
        }
        let packed = pack_scales_for_sm121_mma(&scales, rows, blocks).unwrap();
        // Layout (1, 1, 32, 4, 4): index = ((i32 * 4 + i4) * 4 + i_k)
        for r in 0..rows {
            for b in 0..blocks {
                let i32 = r % 32;
                let i4 = r / 32;
                let idx = (i32 * 4 + i4) * 4 + b;
                assert_eq!(packed[idx], scales[r * blocks + b], "r={r} b={b}");
            }
        }
    }

    #[test]
    fn dynamic_activation_quant_zeros_subnormals_and_clamp() {
        // All zeros: e8m0 = 0, values = 0.
        let zeros = vec![0u16; 32];
        let z = quantize_activations_mxfp8_dynamic(&zeros, 1, 32).unwrap();
        assert_eq!(z.scales_ue8m0, vec![0]);
        assert!(z.data.iter().all(|&b| b == 0));

        // Subnormal amax/448 path: tiny BF16 values.
        let tiny = f32_to_bf16(2f32.powi(-130));
        let mut sub = vec![0u16; 32];
        sub[0] = tiny;
        let s = quantize_activations_mxfp8_dynamic(&sub, 1, 32).unwrap();
        let amax = bf16_to_f32(tiny).abs();
        assert_eq!(s.scales_ue8m0[0], e8m0_from_amax(amax));
        // Reconstruct the specified bit rule independently.
        let bits = (amax / FP8_MAX).to_bits();
        let mant = bits & 0x007F_FFFF;
        let exp = (bits >> 23) & 0xFF;
        let round_up = mant != 0 && (exp != 0 || mant > 0x0040_0000);
        assert_eq!(
            s.scales_ue8m0[0],
            (exp + u32::from(round_up)).min(254) as u8
        );

        // Finite values above 448 are scaled into the E4M3FN range.
        let big = f32_to_bf16(1024.0);
        let mut wide = vec![0u16; 32];
        wide[0] = big;
        wide[1] = f32_to_bf16(-1024.0);
        let c = quantize_activations_mxfp8_dynamic(&wide, 1, 32).unwrap();
        assert!(c.scales_ue8m0[0] > 127);
        let scale = ue8m0_to_f32(c.scales_ue8m0[0]);
        assert!((e4m3fn_to_f32(c.data[0]) * scale - 1024.0).abs() / 1024.0 < 0.07);
        assert!((e4m3fn_to_f32(c.data[1]) * scale + 1024.0).abs() / 1024.0 < 0.07);

        // Infinity saturates the E8M0 exponent and clamps to ±448 before encoding.
        let inf = f32_to_bf16(f32::INFINITY);
        let mut overflow = vec![0u16; 32];
        overflow[0] = inf;
        overflow[1] = f32_to_bf16(f32::NEG_INFINITY);
        let o = quantize_activations_mxfp8_dynamic(&overflow, 1, 32).unwrap();
        assert_eq!(o.scales_ue8m0[0], 254);
        assert_eq!(e4m3fn_to_f32(o.data[0]), 448.0);
        assert_eq!(e4m3fn_to_f32(o.data[1]), -448.0);

        // Exact power-of-two amax/448 does not round the exponent up.
        let exact = f32_to_bf16(448.0); // amax/448 = 1.0 = 2^0, e8m0 = 127
        let mut row = vec![0u16; 32];
        row[3] = exact;
        let e = quantize_activations_mxfp8_dynamic(&row, 1, 32).unwrap();
        assert_eq!(e.scales_ue8m0[0], 127);
        assert_eq!(e4m3fn_to_f32(e.data[3]), 448.0);
    }

    #[test]
    fn dynamic_activation_rejects_bad_shapes() {
        assert!(quantize_activations_mxfp8_dynamic(&[0; 31], 1, 31).is_err());
        assert!(quantize_activations_mxfp8_dynamic(&[0; 16], 1, 32).is_err());
    }

    #[test]
    fn dynamic_weight_quant_roundtrip_zeros_saturation_and_pow2() {
        let zeros = vec![0u8; 2 * 32 * 2];
        let z = quantize_bf16_weight_to_mxfp8_dynamic(&zeros, 2, 32).unwrap();
        assert_eq!(z.scales_ue8m0, vec![0, 0]);
        assert!(z.data.iter().all(|&b| b == 0));
        assert!(dequantize_mxfp8_to_bf16(&z).iter().all(|&b| b == 0));

        let mut rng = Lcg(0x51A7);
        let rows = 4;
        let cols = 64;
        let weights: Vec<u16> = (0..rows * cols)
            .map(|_| {
                let mut v = rng.bf16_weight();
                if bf16_to_f32(v).abs() < 0.25 {
                    v = f32_to_bf16(0.25f32.copysign(bf16_to_f32(v) + 0.25));
                }
                v
            })
            .collect();
        let mat = quantize_bf16_weight_to_mxfp8_dynamic(&bf16_bytes(&weights), rows, cols).unwrap();
        let deq = dequantize_mxfp8_to_bf16(&mat);
        for (i, (&w, &d)) in weights.iter().zip(&deq).enumerate() {
            let orig = bf16_to_f32(w);
            let got = bf16_to_f32(d);
            let rel = (got - orig).abs() / orig.abs();
            assert!(rel < 0.07, "index {i}: orig={orig} deq={got} rel={rel}");
        }

        let mut sat = vec![0u16; 32];
        sat[0] = f32_to_bf16(1024.0);
        sat[1] = f32_to_bf16(-1024.0);
        sat[2] = f32_to_bf16(448.0);
        sat[3] = f32_to_bf16(-448.0);
        let c = quantize_bf16_weight_to_mxfp8_dynamic(&bf16_bytes(&sat), 1, 32).unwrap();
        let scale = ue8m0_to_f32(c.scales_ue8m0[0]);
        assert!((e4m3fn_to_f32(c.data[0]) * scale - 1024.0).abs() / 1024.0 < 0.07);
        assert!((e4m3fn_to_f32(c.data[1]) * scale + 1024.0).abs() / 1024.0 < 0.07);
        let deq_sat = dequantize_mxfp8_to_bf16(&c);
        assert!((bf16_to_f32(deq_sat[2]) - 448.0).abs() / 448.0 < 0.07);
        assert!((bf16_to_f32(deq_sat[3]) + 448.0).abs() / 448.0 < 0.07);

        // Exact power-of-two block: amax = 448, scale = 1, E4M3-representable values survive.
        let mut pow2 = vec![0u16; 32];
        pow2[0] = f32_to_bf16(448.0);
        pow2[1] = f32_to_bf16(-224.0);
        pow2[2] = f32_to_bf16(112.0);
        pow2[3] = f32_to_bf16(1.0);
        let p = quantize_bf16_weight_to_mxfp8_dynamic(&bf16_bytes(&pow2), 1, 32).unwrap();
        assert_eq!(p.scales_ue8m0[0], 127);
        assert_eq!(dequantize_mxfp8_to_bf16(&p), pow2);

        let acts: Vec<u16> = sat.clone();
        let from_act = quantize_activations_mxfp8_dynamic(&acts, 1, 32).unwrap();
        assert_eq!(c.data, from_act.data);
        assert_eq!(c.scales_ue8m0, from_act.scales_ue8m0);
    }

    #[test]
    fn dynamic_weight_quant_rejects_bad_shapes() {
        let w = vec![0u8; 2 * 32 * 2];
        assert!(quantize_bf16_weight_to_mxfp8_dynamic(&w, 2, 31).is_err());
        assert!(quantize_bf16_weight_to_mxfp8_dynamic(&w[..10], 2, 32).is_err());
        assert!(quantize_bf16_weight_to_mxfp8_dynamic(&w, 2, 64).is_err());
        assert!(quantize_bf16_weight_to_mxfp8_dynamic(&[], 0, 32).is_ok());
    }

    #[test]
    fn published_gdp_savings_match_proj_and_wo_bytes() {
        let dir = Path::new("/tmp/nemochonk-meta");
        if !dir.join("params.json").is_file() {
            return;
        }
        let cfg = NemoChonkConfig::from_dir(dir).unwrap();
        let (bf16, mxfp8) = estimate_mxfp8_gdp_savings(&cfg);
        let dim = 3072u64;
        let gdp_proj = 24 * 128 + 24 * 3 * 128 + 24 * 3 * 64 + 24 * 64 + 24 + 24 * 3;
        let gdp_out = 24 * 64;
        let elems = 32 * (gdp_proj * dim + dim * gdp_out);
        assert_eq!(gdp_proj, 18528);
        assert_eq!(bf16, elems * 2);
        assert_eq!(mxfp8, elems + elems / 32);
        assert_eq!(bf16, 3_944_742_912);
        assert_eq!(mxfp8, 2_034_008_064);
        let bf16_gib = bf16 as f64 / (1u64 << 30) as f64;
        let mxfp8_gib = mxfp8 as f64 / (1u64 << 30) as f64;
        assert!((bf16_gib - 3.67).abs() < 0.02, "BF16 GiB {bf16_gib}");
        assert!((mxfp8_gib - 1.89).abs() < 0.02, "MXFP8 GiB {mxfp8_gib}");
        assert!(mxfp8 < bf16);
    }

    #[test]
    fn published_config_savings_match_scaled_matrix_bytes() {
        let dir = Path::new("/tmp/nemochonk-meta");
        if !dir.join("params.json").is_file() {
            return;
        }
        let cfg = NemoChonkConfig::from_dir(dir).unwrap();
        let (bf16, mxfp8) = estimate_mxfp8_trunk_savings(&cfg);
        // 8+1 DSA, 4 dense, 28+1 shared, plus mtp_linear.
        let dim = 3072u64;
        let dsa = {
            let q = 16 * 256;
            let kv = 256;
            let iq = 4 * 128;
            q * dim + kv * dim + kv * dim + dim * q + iq * dim
        };
        let dense = 2 * 12288 * dim;
        let shared = 2 * 4096 * dim;
        let mtp_linear = dim * 2 * dim;
        let elems = 9 * dsa + 4 * dense + 29 * shared + mtp_linear;
        assert_eq!(bf16, elems * 2);
        assert_eq!(mxfp8, elems + elems / 32);
        assert!(mxfp8 < bf16);
    }
}
