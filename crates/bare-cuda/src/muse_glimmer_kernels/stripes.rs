//! Load-time weight layouts shared by EXACT and FAST, including graph replay.
use super::{prefill, FastProjection, MuseGlimmerKernels};
use crate::ffi::{CUtensorMap, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_SWIZZLE_NONE};
use crate::qwen35_kernels::tensor_map;
use crate::{copy_device_async, copy_from_device_on_stream, CudaError, CudaModule, CudaStream};
use std::ffi::c_void;

/// Output rows per group of a striped BF16 projection; `Stripes::GROUP` in
/// `muse_glimmer_decode.cuh`.
pub const GROUP: i32 = 64;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MlpLayout {
    Canonical,
    /// Contiguous 256-input stripes, with all eight scale bits stored.
    Striped,
    /// Same weights, three scale planes with an implicit 01 prefix.
    Six,
}

// EXACT narrow, FAST verification (1..=4 tiles), FAST prefill.
const TILES: [(&str, u32); 6] = [
    ("exact", 4 * (16 + 32) * 144),
    ("t1", 2 * (16 + 128) * 144),
    ("t2", 2 * (32 + 128) * 144),
    ("t3", 2 * (48 + 128) * 144),
    ("t4", 2 * (64 + 128) * 144),
    ("wide", 2 * (128 + 128) * 144),
];
// Four 512-input stages, each holding 32 activations and 32 channels.
const WIDE_SMEM: u32 = 4 * (32 + 32) * 288;

pub(super) struct Kernels {
    check: *mut c_void,
    stripe: *mut c_void,
    pack: *mut c_void,
    // [six][fused][tile]
    mlp: [[[*mut c_void; TILES.len()]; 2]; 2],
    // EXACT prefill: [six][gate or up]
    wide: [[*mut c_void; 2]; 2],
}

impl Kernels {
    pub(super) fn load(module: &CudaModule) -> Result<Self, CudaError> {
        let get = |name: &str| module.function(name).map(|f| f.raw());
        let wide = |name: &str| -> Result<_, CudaError> {
            let f = get(name)?;
            crate::kernels::set_max_dyn_smem(f, WIDE_SMEM as usize, "Muse Glimmer wide MLP")?;
            Ok(f)
        };
        let group = |prefix: &str| -> Result<_, CudaError> {
            let mut funcs = [std::ptr::null_mut(); TILES.len()];
            for (dst, (suffix, bytes)) in funcs.iter_mut().zip(TILES) {
                *dst = get(&format!("{prefix}_{suffix}"))?;
                crate::kernels::set_max_dyn_smem(*dst, bytes as usize, "Muse Glimmer striped MLP")?;
            }
            Ok(funcs)
        };
        Ok(Self {
            check: get("check_mlp_scales")?,
            stripe: get("stripe_mlp")?,
            pack: get("pack_mlp_scales")?,
            mlp: [
                [group("stripe_down")?, group("stripe_gate_up")?],
                [group("six_down")?, group("six_gate_up")?],
            ],
            wide: [
                [wide("wide_stripe_down")?, wide("wide_stripe_gate_up")?],
                [wide("wide_six_down")?, wide("wide_six_gate_up")?],
            ],
        })
    }
}

impl MuseGlimmerKernels {
    /// Convert [gate, up, down] in place, before graph capture. The caller
    /// must keep the entire layer canonical if gate and up quantize differently.
    /// Returns layouts for [gate/up, down]. A launch error aborts model load:
    /// falling back after a partial permutation would read the wrong bytes.
    pub fn prepare_mlp(
        &self,
        s: &CudaStream,
        matrices: [FastProjection; 3],
        h: u32,
        i: u32,
        tmp: u64,
        scratch_bytes: usize,
    ) -> Result<[MlpLayout; 2], CudaError> {
        use MlpLayout::*;
        // Two half-matrix chunks. Multiples of 512 guarantee that both
        // halves contain whole 64/128-row groups, and whole 4 KiB blocks.
        let elements = u64::from(h) * u64::from(i);
        let aligned = |p: u64| p != 0 && p.is_multiple_of(16);
        if elements == 0
            || elements > i32::MAX as u64
            // EXACT prefill launches one grid.y block per 32 outputs.
            || h.max(i) / 32 > 65535
            || !h.is_multiple_of(512)
            || !i.is_multiple_of(512)
            || scratch_bytes < (elements / 4) as usize
            || !aligned(tmp)
            || matrices
                .iter()
                .any(|m| !aligned(m.weights) || !aligned(m.scales))
        {
            return Ok([Canonical; 2]);
        }
        let half = elements as usize / 4;
        let scales = elements as usize / 16;
        let blocks = scales / 4096;
        let mut flags = vec![0; 3 * blocks];
        for (index, m) in matrices.iter().enumerate() {
            let sc = m.scales;
            let dst = tmp + (index * blocks) as u64;
            launch!(self.stripes.check, s, blocks as u32, 1, 256, sc, dst)?;
        }
        copy_from_device_on_stream(&mut flags, tmp, s)?;
        if flags.contains(&2) {
            return Ok([Canonical; 2]);
        }
        let encoding = |bytes: &[u8]| if bytes.contains(&1) { Striped } else { Six };
        let layouts = [
            encoding(&flags[..2 * blocks]),
            encoding(&flags[2 * blocks..]),
        ];
        for (index, m) in matrices.iter().enumerate() {
            let down = index == 2;
            let group = if down { 128 } else { 64 };
            let stripes = if down { i } else { h } / 256;
            let stripe = |p: u64, bytes: usize, width: i32| {
                launch!(
                    self.stripes.stripe,
                    s,
                    (bytes / 4096) as u32,
                    1,
                    256,
                    p,
                    tmp,
                    stripes,
                    group,
                    width
                )?;
                copy_device_async(p, tmp, bytes, s)
            };
            stripe(m.weights, half, 8)?;
            stripe(m.weights + half as u64, half, 8)?;
            let sc = m.scales;
            stripe(sc, scales, 1)?;
            if layouts[usize::from(down)] == Six {
                launch!(self.stripes.pack, s, blocks as u32, 1, 256, sc, tmp, group)?;
                copy_device_async(sc, tmp, scales * 3 / 4, s)?;
            }
        }
        Ok(layouts)
    }

    /// Reorder adjacent BF16 projections with `n` output rows in all into groups of [`GROUP`]
    /// rows, in place and before graph capture. Each matrix must start at a group. Returns the
    /// group for [`Projection`](super::Projection), or zero if the shape does not allow it and
    /// the rows stay canonical. A launch error aborts model load, as in `prepare_mlp`.
    pub fn stripe_projection(
        &self,
        s: &CudaStream,
        [weights, scales]: [u64; 2],
        k: u32,
        n: u32,
        tmp: u64,
        scratch_bytes: usize,
    ) -> Result<i32, CudaError> {
        const BLOCK: usize = 2048;
        let rows = GROUP;
        let group = GROUP as usize;
        let (k, n) = (k as usize, n as usize);
        // Whole groups move through the scratch buffer.
        let bytes = [group * k / 2, group * k / 16];
        let count = scratch_bytes / bytes[0].max(1);
        let aligned = |p: u64| p != 0 && p.is_multiple_of(16);
        if k == 0
            || n == 0
            || !k.is_multiple_of(512)
            || !n.is_multiple_of(group)
            || count == 0
            || ![weights, scales, tmp].into_iter().all(aligned)
        {
            return Ok(0);
        }
        let stripes = (k / 256) as i32;
        for first in (0..n / group).step_by(count) {
            let groups = count.min(n / group - first);
            for ((base, bytes), width) in [weights, scales].into_iter().zip(bytes).zip([8i32, 1]) {
                let p = base + (first * bytes) as u64;
                let len = groups * bytes;
                let blocks = (len / BLOCK) as u32;
                launch!(
                    self.stripes.stripe,
                    s,
                    blocks,
                    1,
                    128,
                    p,
                    tmp,
                    stripes,
                    rows,
                    width
                )?;
                copy_device_async(p, tmp, len, s)?;
            }
        }
        Ok(GROUP)
    }

    /// Striped EXACT prefill still consumes `pack_int` and projects gate
    /// and up separately. Both use 64-channel groups; down uses 128.
    pub fn striped_wide(
        &self,
        s: &CudaStream,
        x: u64,
        m: FastProjection,
        k: u32,
        n: u32,
        rows: u32,
        layout: MlpLayout,
        gate_or_up: bool,
    ) -> Result<(), CudaError> {
        Self::check_projection(k as i32, n as i32, rows, true)?;
        let group = if gate_or_up { 64 } else { 128 };
        check_shape(k, n, rows, group, layout, prefill::is_wide(rows))?;
        let six = i32::from(layout == MlpLayout::Six);
        let (w, sc, g, y) = (m.weights, m.scales, m.global, m.out);
        if matches!((k, group), (6656, 64) | (19968, 128)) && (x | w | sc).is_multiple_of(16) {
            let f = self.stripes.wide[six as usize][usize::from(gate_or_up)];
            let (k, group) = (u64::from(k), u64::from(group));
            let fragments = k / 256 * u64::from(n);
            let weights = tensor_map(w, 128, fragments, [128, 32], CU_TENSOR_MAP_SWIZZLE_128B)?;
            let scales = if six != 0 {
                tensor_map(
                    sc,
                    4 * group,
                    fragments / group * 3,
                    [128, 3],
                    CU_TENSOR_MAP_SWIZZLE_NONE,
                )?
            } else {
                tensor_map(sc, 128, fragments / 8, [128, 4], CU_TENSOR_MAP_SWIZZLE_NONE)?
            };
            // pack_mma32: scales start 16*K bytes into each 64*K-byte
            // block. Eight rows of K/4 bytes, then skip to the next block.
            let xs = tensor_map(
                x + 16 * k,
                k / 4,
                u64::from(rows - 32) * 8 + 8,
                [128, 8],
                CU_TENSOR_MAP_SWIZZLE_NONE,
            )?;
            let maps = [weights, scales, xs];
            return launch!(smem WIDE_SMEM; f, s, rows / 32, n / 32, 544, x, maps, g, n, y);
        }
        launch!(smem prefill::WIDE_MMA_SMEM; self.prefill.wide_mma, s, rows.div_ceil(64), n / 32,
            512, x, w, sc, g, k, n, y, rows, group, six)
    }

    /// Fused gate/up or down on `pack_nvfp4` input. EXACT loads a quarter of a
    /// physical group at a time; FAST loads an entire group for every width.
    pub fn striped_mlp(
        &self,
        s: &CudaStream,
        x: u64,
        matrix: FastProjection,
        up: Option<FastProjection>,
        k: u32,
        n: u32,
        rows: u32,
        layout: MlpLayout,
        exact: bool,
    ) -> Result<(), CudaError> {
        let group = if up.is_some() { 64 } else { 128 };
        check_shape(k, n, rows, group, layout, !exact || rows <= 16)?;
        let six = layout == MlpLayout::Six;
        let channels = if exact { group / 4 } else { group };
        let (tile, tokens, threads) = if exact {
            (0, 16, 160)
        } else if rows <= 64 {
            (rows.div_ceil(16) as usize, rows.next_multiple_of(16), 160)
        } else {
            (5, 128, 288)
        };
        let (k64, r64) = (u64::from(k), u64::from(rows));
        let fragments = k64 / 256 * u64::from(n);
        let mut maps = [const { CUtensorMap([0; 16]) }; 6];
        maps[0] = tensor_map(x, k64 / 2, r64, [128, tokens], CU_TENSOR_MAP_SWIZZLE_128B)?;
        maps[1] = tensor_map(
            x + r64 * k64 / 2,
            k64 / 16,
            r64,
            [16, tokens],
            CU_TENSOR_MAP_SWIZZLE_NONE,
        )?;
        // Compressed EXACT tiles select a quarter-row from each of three
        // planes. All other scale tiles span contiguous 128-byte rows.
        let (width, height, shape) = if six && exact {
            (
                4 * u64::from(group),
                fragments * 3 / u64::from(group),
                [4 * channels, 3],
            )
        } else {
            let bytes = if six { 12 } else { 16 };
            (
                128,
                fragments * u64::from(bytes) / 128,
                [128, channels * bytes / 128],
            )
        };
        for (pair, m) in maps[2..]
            .as_chunks_mut::<2>()
            .0
            .iter_mut()
            .zip(std::iter::once(matrix).chain(up))
        {
            pair[0] = tensor_map(
                m.weights,
                128,
                fragments,
                [128, channels],
                CU_TENSOR_MAP_SWIZZLE_128B,
            )?;
            pair[1] = tensor_map(m.scales, width, height, shape, CU_TENSOR_MAP_SWIZZLE_NONE)?;
        }
        let f = self.stripes.mlp[usize::from(six)][usize::from(up.is_some())][tile];
        let (g, ug, out) = (matrix.global, up.map_or(0, |m| m.global), matrix.out);
        let (gx, gy) = if rows <= 64 {
            (n / channels, 1)
        } else {
            (rows.div_ceil(128), n / channels)
        };
        launch!(smem TILES[tile].1; f, s, gx, gy, threads, maps, g, ug, out, k, n, rows)
    }
}

fn check_shape(
    k: u32,
    n: u32,
    rows: u32,
    group: u32,
    layout: MlpLayout,
    width_ok: bool,
) -> Result<(), CudaError> {
    if layout != MlpLayout::Canonical
        && width_ok
        && rows > 0
        && k > 0
        && n > 0
        && k.is_multiple_of(512)
        && n.is_multiple_of(group)
        && u64::from(k) * u64::from(n) <= i32::MAX as u64
        && k.max(n) <= i32::MAX as u32 / rows
        && n / group <= 65535
    {
        return Ok(());
    }
    Err(CudaError {
        code: -1,
        name: "SHAPE".into(),
        op: "muse_glimmer_striped_mlp",
        message: format!("invalid {layout:?} MLP tile (rows={rows}, k={k}, n={n}, group={group})"),
    })
}
