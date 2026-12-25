//! Wide prefill tiles, grouped attention and the NVFP4 KV format.
//! Kernels: `muse_glimmer_{prefill,fast,step,flash}.cuh`.
use crate::ffi::{CUtensorMap, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_SWIZZLE_NONE};
use crate::qwen35_kernels::tensor_map;
use crate::{CudaError, CudaModule, CudaStream};
use std::ffi::c_void;

// Dynamic shared memory, matching the stage structs in the kernels.
const WIDE_PROJ_SMEM: u32 = 2 * 32 * 512 * 2 + 16 * 512 * 4;
pub(super) const WIDE_MMA_SMEM: u32 = 4 * 4 * (128 * 16 + 64 * 4 + 64 * 16 + 3 * 32 * 4);
const FAST_MLP_SMEM: u32 = 2 * (2 * 128 * 128 + 2 * 128 * 16);
const STEP_MLP_SMEM: u32 = 2 * ((16 + 128) * 128 + (16 + 128) * 16);
const FAST_PROJ_SMEM: u32 = 2 * (128 * 128 + 64 * 128);
const GQA_SMEM: u32 = 8 * 16 * 130 * 4;
/// `FlashStage<STEP_ROWS>`: two stages of 32 keys and the tile's rows, each for K and V.
const FLASH_TREE_SMEM: u32 = 2 * (2 * 32 + super::STEP_ROWS as u32) * 256;
/// Bytes of one split-K partial: 128 sums, the maximum and the denominator.
const PARTIAL: usize = 130 * 4;
const STREAMS: u32 = 8;

/// Exact wide kernels run on whole 32-row blocks.
pub(super) fn is_wide(rows: u32) -> bool {
    rows >= 32 && rows.is_multiple_of(32)
}

/// Layout of one KV plane. `Nvfp4` holds E2M1 nibbles, then one E4M3 scale per
/// 16 channels, with the fixed unit global scale the checkpoint was trained on.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum KvFormat {
    #[default]
    Bf16,
    Nvfp4,
}
impl KvFormat {
    /// `(offset, bytes)` of the per-token pieces of `slot` in a plane.
    pub fn slot_parts(self, slot: usize, capacity: usize) -> [(usize, usize); 2] {
        match self {
            Self::Bf16 => [(slot * 512, 512), (0, 0)],
            Self::Nvfp4 => [(slot * 128, 128), (capacity * 128 + slot * 16, 16)],
        }
    }
    /// Bytes of one K or V plane with `capacity` tokens and two 128-wide heads.
    pub fn plane_bytes(self, capacity: usize) -> usize {
        capacity * if self == Self::Bf16 { 512 } else { 128 + 16 }
    }
}

/// Arguments shared by the grouped attention kernels. Layout matches `AttArgs`.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Attention {
    pub q: u64,
    pub keys: u64,
    pub values: u64,
    pub gate: u64,
    pub out: u64,
    /// Split-K scratch, see `MuseGlimmerKernels::partial_bytes`.
    pub partials: u64,
    /// A device `Step` whose rows may be siblings, or zero for causal rows at `pos`.
    pub step: u64,
    pub pos: i32,
    pub capacity: i32,
    /// Zero for causal attention over the whole history.
    pub window: i32,
}

/// One NVFP4 matrix with its output. Layout matches `mg_fast::Matrix`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct FastProjection {
    pub weights: u64,
    pub scales: u64,
    pub global: u64,
    pub out: u64,
}

pub(super) struct Kernels {
    pack_wide: *mut c_void,
    pack_mma32: *mut c_void,
    wide_proj: *mut c_void,
    pub(super) wide_mma: *mut c_void,
    pack_nvfp4: *mut c_void,
    fast_gate_up: *mut c_void,
    fast_down: *mut c_void,
    fast_proj: *mut c_void,
    step_gate_up: *mut c_void,
    step_down: *mut c_void,
    pack_kv: *mut c_void,
    att_merge: *mut c_void,
    // Indexed by KvFormat.
    gqa_prefill: [*mut c_void; 2],
    gqa_split: [*mut c_void; 2],
    gqa_tree: [*mut c_void; 2],
    gqa_split16: [*mut c_void; 2],
    flash_tree_merge: *mut c_void,
    flash_tree4: [*mut c_void; 2],
    flash_tree: [*mut c_void; 2],
    flash_prefill4: [*mut c_void; 2],
}

impl Kernels {
    pub(super) fn load(module: &CudaModule) -> Result<Self, CudaError> {
        let get = |name: &str| module.function(name).map(|f| f.raw());
        let shared = |name: &str, bytes: u32| -> Result<_, CudaError> {
            let f = get(name)?;
            crate::kernels::set_max_dyn_smem(f, bytes as usize, "Muse Glimmer staged tile")?;
            Ok(f)
        };
        Ok(Self {
            pack_wide: get("pack_wide")?,
            pack_mma32: get("pack_mma32")?,
            wide_proj: shared("wide_proj", WIDE_PROJ_SMEM)?,
            wide_mma: shared("wide_mma", WIDE_MMA_SMEM)?,
            pack_nvfp4: get("pack_nvfp4")?,
            fast_gate_up: shared("fast_gate_up", FAST_MLP_SMEM)?,
            fast_down: shared("fast_down", FAST_MLP_SMEM)?,
            fast_proj: shared("fast_proj", FAST_PROJ_SMEM)?,
            step_gate_up: shared("step_gate_up", STEP_MLP_SMEM)?,
            step_down: shared("step_down", STEP_MLP_SMEM)?,
            pack_kv: get("pack_kv")?,
            att_merge: get("att_merge")?,
            gqa_prefill: [
                shared("gqa_prefill_bf16", GQA_SMEM)?,
                shared("gqa_prefill_nvfp4", GQA_SMEM)?,
            ],
            gqa_split: [get("gqa_split_bf16")?, get("gqa_split_nvfp4")?],
            gqa_tree: [get("gqa_tree_bf16")?, get("gqa_tree_nvfp4")?],
            gqa_split16: [get("gqa_split16_bf16")?, get("gqa_split16_nvfp4")?],
            flash_tree_merge: get("flash_tree_merge")?,
            flash_tree4: [get("flash_tree4_bf16")?, get("flash_tree4_nvfp4")?],
            flash_tree: [
                shared("flash_tree_bf16", FLASH_TREE_SMEM)?,
                shared("flash_tree_nvfp4", FLASH_TREE_SMEM)?,
            ],
            flash_prefill4: [get("flash_prefill4_bf16")?, get("flash_prefill4_nvfp4")?],
        })
    }

    pub(super) fn pack_int(
        &self,
        s: &CudaStream,
        x: u64,
        out: u64,
        k: u32,
        n: u32,
        global: f32,
    ) -> Result<(), CudaError> {
        launch!(self.pack_mma32, s, n / 256, 1, 256, x, out, n, global, k)
    }

    pub(super) fn project(
        &self,
        s: &CudaStream,
        x: u64,
        w: u64,
        sc: u64,
        g: u64,
        k: i32,
        n: i32,
        y: u64,
        rows: u32,
        packed: bool,
        group: i32,
    ) -> Result<(), CudaError> {
        if packed {
            let canonical = 0i32;
            return launch!(smem WIDE_MMA_SMEM; self.wide_mma, s, rows.div_ceil(64), n as u32 / 32,
                512, x, w, sc, g, k, n, y, rows, canonical, canonical);
        }
        launch!(smem WIDE_PROJ_SMEM; self.wide_proj, s, rows / 32, n as u32 / 16, 256,
            x, w, sc, g, k, n, y, group)
    }
}

fn shape(ok: bool, op: &'static str, message: impl FnOnce() -> String) -> Result<(), CudaError> {
    if ok {
        return Ok(());
    }
    Err(CudaError {
        code: -1,
        name: "SHAPE".into(),
        message: message(),
        op,
    })
}

/// Whether tiles of `channels` rows stay within a group of a striped matrix.
fn check_group(group: i32, channels: i32) -> bool {
    (group == 0 || group == super::GROUP) && group % channels == 0
}

fn check_attention(a: &Attention, rows: u32) -> Result<(), CudaError> {
    let ok = (1..=512).contains(&rows)
        && a.pos >= 0
        && a.window >= 0
        && a.capacity > 0
        && a.pos.checked_add(rows as i32).is_some()
        // The ring must keep the first row's window while the tile is written.
        && (a.step != 0
            || a.window == 0 && a.pos + rows as i32 <= a.capacity
            || a.window > 0
                && (a.pos + rows as i32).min(a.window + rows as i32 - 1) <= a.capacity);
    shape(ok, "muse_glimmer_attention", || {
        format!("invalid attention tile (rows={rows}, {a:?})")
    })
}

impl super::MuseGlimmerKernels {
    /// Prepare BF16 rows for a wide exact projection. Same size as the input.
    pub fn pack_wide(
        &self,
        s: &CudaStream,
        x: u64,
        out: u64,
        k: u32,
        rows: u32,
    ) -> Result<(), CudaError> {
        shape(
            is_wide(rows) && k.is_multiple_of(512) && k.checked_mul(rows).is_some(),
            "muse_glimmer_pack_wide",
            || format!("invalid wide tile (rows={rows}, k={k})"),
        )?;
        let blocks = (k / 4 * rows).div_ceil(256);
        launch!(self.prefill.pack_wide, s, blocks, 1, 256, x, out, k, rows)
    }

    /// Quantize rows to packed NVFP4: nibbles, then E4M3 scales.
    pub fn pack_nvfp4(
        &self,
        s: &CudaStream,
        x: u64,
        out: u64,
        k: u32,
        rows: u32,
        global: f32,
    ) -> Result<(), CudaError> {
        let n = k.checked_mul(rows).unwrap_or(0);
        shape(
            n > 0 && n <= i32::MAX as u32 && k.is_multiple_of(256),
            "muse_glimmer_pack_nvfp4",
            || format!("invalid NVFP4 tile (rows={rows}, k={k})"),
        )?;
        launch!(
            self.prefill.pack_nvfp4,
            s,
            n / 256,
            1,
            64,
            x,
            out,
            n,
            global
        )
    }

    /// FAST MLP projection of `pack_nvfp4` rows. With `up`, `matrix` is the gate
    /// projection and the output is the SwiGLU product of both. A row has the same bits at
    /// every width up to `WIDE_STEP_ROWS`.
    pub fn fast_mlp(
        &self,
        s: &CudaStream,
        x: u64,
        matrix: FastProjection,
        up: Option<FastProjection>,
        k: u32,
        n: u32,
        rows: u32,
    ) -> Result<(), CudaError> {
        if (17..=super::WIDE_STEP_ROWS).contains(&rows) {
            return self.wide_step_mlp(s, x, matrix, up, k, n, rows);
        }
        let channels = if up.is_some() { 64 } else { 128 };
        shape(
            rows > 0 && k > 0 && k.is_multiple_of(256) && n > 0 && n.is_multiple_of(channels),
            "muse_glimmer_fast_mlp",
            || format!("invalid FAST MLP tile (rows={rows}, k={k}, n={n})"),
        )?;
        let (k64, n64, r64) = (u64::from(k), u64::from(n), u64::from(rows));
        let values =
            |p, rows, tile| tensor_map(p, k64 / 2, rows, [128, tile], CU_TENSOR_MAP_SWIZZLE_128B);
        let scales =
            |p, rows, tile| tensor_map(p, k64 / 16, rows, [16, tile], CU_TENSOR_MAP_SWIZZLE_NONE);
        let mut maps = [const { CUtensorMap([0; 16]) }; 6];
        let narrow = rows <= 16;
        let tokens = if narrow { 16 } else { 128 };
        maps[0] = values(x, r64, tokens)?;
        maps[1] = scales(x + r64 * k64 / 2, r64, tokens)?;
        maps[2] = values(matrix.weights, n64, channels)?;
        maps[3] = scales(matrix.scales, n64, channels)?;
        let (g, out) = (matrix.global, matrix.out);
        let (mut ug, mut f) = (0u64, self.prefill.fast_down);
        if let Some(up) = up {
            maps[4] = values(up.weights, n64, channels)?;
            maps[5] = scales(up.scales, n64, channels)?;
            ug = up.global;
            f = self.prefill.fast_gate_up;
        }
        if narrow {
            f = if up.is_some() {
                self.prefill.step_gate_up
            } else {
                self.prefill.step_down
            };
            return launch!(smem STEP_MLP_SMEM; f, s, n / channels, 1, 160,
                maps, g, ug, out, k, n, rows);
        }
        launch!(smem FAST_MLP_SMEM; f, s, rows.div_ceil(128), n / channels, 288,
            maps, g, ug, out, k, n, rows)
    }

    /// `wide_step_fused` for up to 16 rows.
    pub fn step_fused(
        &self,
        s: &CudaStream,
        x: u64,
        m: impl Into<super::Projection>,
        k: i32,
        rows: u32,
    ) -> Result<(), CudaError> {
        assert!((1..=16).contains(&rows));
        self.wide_step_fused(s, x, m, k, rows)
    }

    /// Wide BF16 `projection` of a matrix in groups of `group` rows, or canonical if zero.
    pub fn wide_projection(
        &self,
        s: &CudaStream,
        x: u64,
        m: FastProjection,
        k: i32,
        n: i32,
        rows: u32,
        group: i32,
    ) -> Result<(), CudaError> {
        Self::check_projection(k, n, rows, false)?;
        shape(is_wide(rows) && check_group(group, 16), "muse_glimmer_wide_projection", || {
            format!("invalid wide projection (rows={rows}, group={group})")
        })?;
        let (w, sc, g, y) = (m.weights, m.scales, m.global, m.out);
        self.prefill.project(s, x, w, sc, g, k, n, y, rows, false, group)
    }

    /// FAST projections of one BF16 input through up to four matrices, all in groups of
    /// `group` rows, or canonical if zero.
    pub fn fast_projections(
        &self,
        s: &CudaStream,
        x: u64,
        matrices: &[(FastProjection, u32)],
        k: u32,
        rows: u32,
        group: i32,
    ) -> Result<(), CudaError> {
        let ok = rows > 0
            && k > 0
            && k.is_multiple_of(if group == 0 { 64 } else { 256 })
            && check_group(group, 8)
            && (1..=4).contains(&matrices.len())
            && matrices.iter().all(|&(_, n)| n > 0 && n.is_multiple_of(64));
        shape(ok, "muse_glimmer_fast_projections", || {
            format!("invalid FAST projection tile (rows={rows}, k={k}, {matrices:?})")
        })?;
        let map = tensor_map(
            x,
            u64::from(k) * 2,
            u64::from(rows),
            [128, 128],
            CU_TENSOR_MAP_SWIZZLE_128B,
        )?;
        let mut mats = [FastProjection::default(); 4];
        // CUDA aligns int4 parameters to 16 bytes.
        #[repr(C, align(16))]
        struct Outputs([i32; 4]);
        let mut outputs = Outputs([0; 4]);
        for (i, &(m, n)) in matrices.iter().enumerate() {
            mats[i] = m;
            outputs.0[i] = n as i32;
        }
        let columns = matrices.iter().map(|&(_, n)| n / 64).sum();
        launch!(smem FAST_PROJ_SMEM; self.prefill.fast_proj, s, rows.div_ceil(128), columns, 256,
            map, mats, outputs, k, rows, group)
    }

    /// Quantize normalized K or V rows `[rows][2][128]` into an NVFP4 plane, at
    /// `pos` or at the position of the device tile `step`.
    pub fn pack_kv(
        &self,
        s: &CudaStream,
        x: u64,
        plane: u64,
        step: u64,
        pos: u32,
        capacity: u32,
        rows: u32,
    ) -> Result<(), CudaError> {
        launch!(
            self.prefill.pack_kv,
            s,
            rows,
            1,
            256,
            x,
            plane,
            step,
            pos,
            capacity
        )
    }

    /// Scratch for `gqa_attention` with `split` or `flash_attention` partials.
    pub fn partial_bytes(rows: usize, splits: usize) -> usize {
        rows * 32 * splits * PARTIAL
    }

    /// Bit-identical to `attention` and `step_attention`, sharing KV loads across query
    /// heads. `split` spreads a few rows over 16 blocks each and needs
    /// `partial_bytes(rows, 8)`; otherwise each block reduces in shared memory.
    pub fn gqa_attention(
        &self,
        s: &CudaStream,
        a: &Attention,
        kv: KvFormat,
        rows: u32,
        split: bool,
    ) -> Result<(), CudaError> {
        check_attention(a, rows)?;
        let args = *a;
        if !split {
            return launch!(smem GQA_SMEM; self.prefill.gqa_prefill[kv as usize],
                s, 2, rows, 512, args);
        }
        // Smaller grids need more warps per KV head to keep the SMs busy.
        let (f, threads) = if rows == 16 {
            (self.prefill.gqa_split16[kv as usize], 64)
        } else {
            (self.prefill.gqa_split[kv as usize], 128)
        };
        launch!(f, s, 2 * STREAMS, rows, threads, args)?;
        self.merge(s, a, rows, STREAMS)
    }

    /// Share history across six rows with the same eight partials as split GQA.
    pub fn gqa_tree(
        &self,
        s: &CudaStream,
        a: &Attention,
        kv: KvFormat,
        rows: u32,
    ) -> Result<(), CudaError> {
        check_attention(a, rows)?;
        shape(
            a.step == 0 || rows <= super::STEP_ROWS as u32,
            "gqa_tree",
            || format!("invalid Step width {rows}"),
        )?;
        let args = *a;
        launch!(
            self.prefill.gqa_tree[kv as usize],
            s,
            2 * STREAMS,
            rows.div_ceil(6),
            384,
            args,
            rows
        )?;
        self.merge(s, a, rows, STREAMS)
    }

    /// FAST decode uses the same stripe partition even for one row.
    /// Requires partial_bytes(rows, 6) scratch.
    pub fn flash_tree(
        &self,
        s: &CudaStream,
        a: &Attention,
        kv: KvFormat,
        rows: u32,
    ) -> Result<(), CudaError> {
        check_attention(a, rows)?;
        shape(
            rows <= super::STEP_ROWS as u32,
            "flash_tree",
            || format!("invalid flash tree width {rows}"),
        )?;
        let args = *a;
        let splits = 6u32;
        // 2 KV heads x 6 splits x 4 row groups fill 48 SMs at M=16 and 32.
        let (f, warps, smem) = if rows <= 16 {
            (self.prefill.flash_tree4[kv as usize], 4, 0)
        } else {
            (self.prefill.flash_tree[kv as usize], 8, FLASH_TREE_SMEM)
        };
        launch!(
            smem smem;
            f,
            s,
            2 * splits,
            rows.div_ceil(warps),
            32 * warps,
            args,
            rows,
            splits
        )?;
        let (partials, gate, out) = (a.partials, a.gate, a.out);
        launch!(
            self.prefill.flash_tree_merge,
            s,
            16,
            rows,
            256,
            partials,
            gate,
            out
        )
    }

    /// FAST causal attention with Tensor Core scores and values. Needs
    /// `partial_bytes(rows, splits)`.
    pub fn flash_attention(
        &self,
        s: &CudaStream,
        a: &Attention,
        kv: KvFormat,
        rows: u32,
        splits: u32,
    ) -> Result<(), CudaError> {
        check_attention(a, rows)?;
        shape(
            splits > 0 && a.step == 0,
            "muse_glimmer_flash",
            || format!("FAST attention takes causal tiles (splits={splits}, {a:?})"),
        )?;
        let args = *a;
        let f = self.prefill.flash_prefill4[kv as usize];
        launch!(f, s, 2 * splits, rows.div_ceil(4), 128, args, rows, splits)?;
        self.merge(s, a, rows, splits)
    }

    fn merge(
        &self,
        s: &CudaStream,
        a: &Attention,
        rows: u32,
        splits: u32,
    ) -> Result<(), CudaError> {
        let (partials, gate, out) = (a.partials, a.gate, a.out);
        launch!(
            self.prefill.att_merge,
            s,
            8,
            rows,
            512,
            partials,
            gate,
            out,
            splits
        )
    }
}

#[cfg(test)]
mod step_tests {
    use super::super::{Begin, MuseGlimmerKernels, Ring, Step, STEP_ROWS};
    use super::{Attention, KvFormat};
    use crate::{
        copy_device_async, copy_from_device_sync, copy_to_device_sync, CudaContext, CudaStream,
        DeviceBuffer,
    };

    fn upload(bytes: &[u8]) -> DeviceBuffer {
        let b = DeviceBuffer::alloc(bytes.len()).unwrap();
        copy_to_device_sync(b.as_device_ptr(), bytes).unwrap();
        b
    }
    fn read(b: &DeviceBuffer, len: usize) -> Vec<u8> {
        let mut out = vec![0; len];
        copy_from_device_sync(&mut out, b.as_device_ptr()).unwrap();
        out
    }
    fn random(seed: u64) -> impl FnMut() -> u64 {
        let mut x = seed;
        move || {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            x
        }
    }
    /// BF16 values in `[-scale, scale]`.
    fn noise(n: usize, seed: u64, scale: f32) -> Vec<u8> {
        let mut next = random(seed);
        let value = |r: u64| ((r % 2001) as f32 / 1000. - 1.) * scale;
        (0..n)
            .flat_map(|_| ((value(next()).to_bits() >> 16) as u16).to_le_bytes())
            .collect()
    }
    fn tile(pos: i32, parents: &[usize]) -> Step {
        let mut step = Step {
            pos,
            rows: parents.len() as i32,
            ..Default::default()
        };
        for r in 0..STEP_ROWS {
            step.anc[r] = [r as u8; STEP_ROWS];
            step.parent[r] = -1;
            if let (true, Some(&parent)) = (r > 0, parents.get(r)) {
                let depth = step.depth[parent] as usize + 1;
                (step.parent[r], step.depth[r]) = (parent as i32, depth as i32);
                step.anc[r] = step.anc[parent];
                step.anc[r][depth..].fill(r as u8);
            }
        }
        step
    }

    /// Every row of a tree must equal the same row alone on a causal copy of its path.
    #[test]
    fn muse_glimmer_flash_tree_matches_single_rows_up_to_64() {
        let Some(device) = crate::test_device() else {
            return;
        };
        let _ctx = CudaContext::primary(&device).unwrap();
        let s = CudaStream::new().unwrap();
        let m = MuseGlimmerKernels::load().unwrap();
        let q = upload(&noise(64 * 4096, 1, 8.));
        let gate = upload(&noise(64 * 4096, 2, 4.));
        let out = DeviceBuffer::alloc(64 * 8192).unwrap();
        let partials = DeviceBuffer::alloc(MuseGlimmerKernels::partial_bytes(64, 6)).unwrap();
        let mut next = random(77);
        for (window, cap) in [(0, 4300), (2048, 2175)] {
            let rows = cap as usize;
            let plain = [3, 4].map(|seed| upload(&noise(rows * 256, seed, 1.)));
            for format in [KvFormat::Bf16, KvFormat::Nvfp4] {
                let bytes = format.plane_bytes(rows);
                let planes = plain.each_ref().map(|x| {
                    let plane = DeviceBuffer::alloc(bytes).unwrap();
                    let (from, to) = (x.as_device_ptr(), plane.as_device_ptr());
                    if format == KvFormat::Nvfp4 {
                        m.pack_kv(&s, from, to, 0, 0, cap as u32, cap as u32)
                            .unwrap();
                    } else {
                        copy_device_async(to, from, bytes, &s).unwrap();
                    }
                    plane
                });
                let linear = [(); 2].map(|_| DeviceBuffer::alloc(bytes).unwrap());
                for pos in [0, 9, 1985, 2040, 2130, 4095, 4200] {
                    for n in [1usize, 16, 17, 31, 32, 33, 48, 63, 64] {
                        for chain in [false, true] {
                            // A chain reaches depth 63. A random tree has siblings everywhere.
                            let parents: Vec<_> = (0..n)
                                .map(|r| match r {
                                    0 => 0,
                                    _ if chain => r - 1,
                                    _ => r - 1 - next() as usize % r.min(6),
                                })
                                .collect();
                            let step = tile(pos, &parents);
                            let device = DeviceBuffer::alloc(size_of::<Step>()).unwrap();
                            step.write(device.as_device_ptr()).unwrap();
                            let a = Attention {
                                q: q.as_device_ptr(),
                                keys: planes[0].as_device_ptr(),
                                values: planes[1].as_device_ptr(),
                                gate: gate.as_device_ptr(),
                                out: out.as_device_ptr(),
                                partials: partials.as_device_ptr(),
                                step: device.as_device_ptr(),
                                pos: 0,
                                capacity: cap,
                                window,
                            };
                            m.flash_tree(&s, &a, format, n as u32).unwrap();
                            s.synchronize().unwrap();
                            let got = read(&out, n * 8192);
                            for (to, from) in linear.iter().zip(&planes) {
                                let (to, from) = (to.as_device_ptr(), from.as_device_ptr());
                                copy_device_async(to, from, bytes, &s).unwrap();
                            }
                            for r in 0..n {
                                let depth = step.depth[r];
                                for d in 0..=depth {
                                    let row = i32::from(step.anc[r][d as usize]);
                                    let [src, dst] = [row, d].map(|i| ((pos + i) % cap) as usize);
                                    let parts = format.slot_parts(src, rows);
                                    for ((src, len), (dst, _)) in
                                        parts.into_iter().zip(format.slot_parts(dst, rows))
                                    {
                                        for (to, from) in linear.iter().zip(&planes) {
                                            if len > 0 {
                                                let to = to.as_device_ptr() + dst as u64;
                                                let from = from.as_device_ptr() + src as u64;
                                                copy_device_async(to, from, len, &s).unwrap();
                                            }
                                        }
                                    }
                                }
                                let at = r as u64 * 8192;
                                let one = Attention {
                                    q: a.q + at,
                                    gate: a.gate + at,
                                    out: a.out + at,
                                    keys: linear[0].as_device_ptr(),
                                    values: linear[1].as_device_ptr(),
                                    step: 0,
                                    pos: pos + depth,
                                    ..a
                                };
                                m.flash_tree(&s, &one, format, 1).unwrap();
                            }
                            s.synchronize().unwrap();
                            assert!(
                                read(&out, n * 8192) == got,
                                "{format:?} window={window} pos={pos} rows={n} chain={chain}"
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn muse_glimmer_commit_moves_paths_of_up_to_64_rows() {
        let Some(device) = crate::test_device() else {
            return;
        };
        let _ctx = CudaContext::primary(&device).unwrap();
        let s = CudaStream::new().unwrap();
        let m = MuseGlimmerKernels::load().unwrap();
        const TAP: usize = 5 * 6656 * 2;
        let caps = [(100usize, KvFormat::Bf16), (64, KvFormat::Bf16), (90, KvFormat::Nvfp4)];
        let paths: [Vec<usize>; 5] = [
            (0..64).collect(),
            (0..64).filter(|r| r % 3 != 1).collect(),
            (0..40).chain(41..64).collect(),
            [0].into_iter().chain(31..64).collect(),
            vec![0, 63],
        ];
        let tap_host = noise(64 * TAP / 2, 9, 5.);
        for path in &paths {
            for base in [3usize, 70, 1000] {
                let hosts: Vec<_> = (0..6)
                    .map(|i| {
                        let (cap, format) = caps[i / 2];
                        noise(format.plane_bytes(cap) / 2, 20 + i as u64, 3.)
                    })
                    .collect();
                let planes: Vec<_> = hosts.iter().map(|h| upload(h)).collect();
                let table: Vec<u8> = (0..3)
                    .flat_map(|i| {
                        let ring = Ring {
                            kv: [0, 1].map(|j| planes[2 * i + j].as_device_ptr()),
                            capacity: caps[i].0 as i32,
                            format: caps[i].1 as i32,
                        };
                        let mut bytes = ring.kv.map(u64::to_le_bytes).concat();
                        bytes.extend(ring.capacity.to_le_bytes());
                        bytes.extend(ring.format.to_le_bytes());
                        bytes
                    })
                    .collect();
                let table = upload(&table);
                let taps = upload(&tap_host);
                let step = DeviceBuffer::alloc(size_of::<Step>()).unwrap();
                let mut begin = Begin {
                    base: base as i32,
                    keep: path.len() as i32,
                    ..Default::default()
                };
                for (dst, &row) in begin.path.iter_mut().zip(path) {
                    *dst = row as i32;
                }
                m.begin(&s, step.as_device_ptr(), begin).unwrap();
                let (step, table) = (step.as_device_ptr(), table.as_device_ptr());
                m.commit(&s, step, table, 3, taps.as_device_ptr()).unwrap();
                s.synchronize().unwrap();
                for (i, host) in hosts.iter().enumerate() {
                    let (cap, format) = caps[i / 2];
                    let mut want = host.clone();
                    for (to, &from) in path.iter().enumerate() {
                        let from = format.slot_parts((base + from) % cap, cap);
                        let to = format.slot_parts((base + to) % cap, cap);
                        for ((from, n), (to, _)) in from.into_iter().zip(to) {
                            want[to..to + n].copy_from_slice(&host[from..from + n]);
                        }
                    }
                    assert!(read(&planes[i], want.len()) == want, "plane {i} {base} {path:?}");
                }
                let mut want = tap_host.clone();
                for (to, &from) in path.iter().enumerate() {
                    want[to * TAP..(to + 1) * TAP]
                        .copy_from_slice(&tap_host[from * TAP..(from + 1) * TAP]);
                }
                assert!(read(&taps, want.len()) == want, "taps {path:?}");
            }
        }
    }

    /// The tree holds the most probable paths, and a smaller tree is a prefix of a larger one.
    #[test]
    fn muse_glimmer_draft_tree_grows_to_64_rows() {
        const V: usize = 512;
        let Some(device) = crate::test_device() else {
            return;
        };
        let _ctx = CudaContext::primary(&device).unwrap();
        let s = CudaStream::new().unwrap();
        let m = MuseGlimmerKernels::load().unwrap();
        let mut next = random(5);
        let ids: Vec<i32> = (0..15)
            .flat_map(|d| (0..16).map(move |c| (d * 131 + c * 29) % V as i32))
            .collect();
        let cases = [(false, 0.7_f64), (true, 0.6)]
            .into_iter()
            .flat_map(|policy| [0.5f32, 4., 30.].map(|spread| (policy, spread)));
        for ((exact, sharpness), spread) in cases {
            let vals: Vec<f32> = (0..240)
                .map(|i| -((i % 16) as f32) / 16. * spread + (next() % 100) as f32 / 1000.)
                .collect();
            let bytes = |x: &[f32]| x.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>();
            let top_ids = upload(&ids.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>());
            let top_vals = upload(&bytes(&vals));
            // A zero codebook leaves the head's scores, which the host can follow.
            let zero = upload(&vec![0; V * 512]);
            let step = DeviceBuffer::alloc(size_of::<Step>()).unwrap();
            let grow = |chain: i32, budget: i32| {
                let begin = Begin {
                    pos: 7,
                    rows: 1,
                    ids: [11; STEP_ROWS],
                    ..Default::default()
                };
                let (st, z) = (step.as_device_ptr(), zero.as_device_ptr());
                let (i, v) = (top_ids.as_device_ptr(), top_vals.as_device_ptr());
                m.begin(&s, st, begin).unwrap();
                m.draft_tree(
                    &s, st, i, v, z, z, z, V as i32, V as i32, 0, chain, budget, exact,
                )
                .unwrap();
                Step::read(st, &s).unwrap()
            };
            let full = grow(0, 64);
            assert_eq!(full.rows, 64);
            for budget in [2, 16, 32, 48] {
                let part = grow(0, budget);
                let n = budget as usize;
                assert_eq!(part.rows, budget);
                assert_eq!(part.ids[..n], full.ids[..n]);
                assert_eq!(part.prob[..n], full.prob[..n]);
                assert_eq!(part.anc[..n], full.anc[..n]);
            }
            let scores = |d: usize| {
                let e: Vec<f64> = (0..16)
                    .map(|c| (sharpness * f64::from(vals[d * 16 + c])).exp())
                    .collect();
                let sum: f64 = e.iter().sum();
                e.into_iter().map(move |x| x / sum).collect::<Vec<_>>()
            };
            let mut unused = Vec::new();
            let mut used = std::collections::HashSet::new();
            for r in 1..64 {
                let (p, d) = (full.parent[r] as usize, full.depth[r] as usize);
                assert!(p < r && d == full.depth[p] as usize + 1);
                assert_eq!(full.anc[r][..d], full.anc[p][..d]);
                assert!(full.anc[r][d..].iter().all(|&a| a as usize == r));
                assert!(full.prob[r] <= full.prob[r - 1]);
                assert!(used.insert((p, full.ids[r])), "duplicate child");
            }
            for r in 0..64 {
                let d = full.depth[r] as usize;
                if d == 15 {
                    continue;
                }
                for (c, share) in scores(d).into_iter().enumerate() {
                    let p = f64::from(full.prob[r]) * share;
                    match (1..64).find(|&k| {
                        full.parent[k] == r as i32 && full.ids[k] == ids[d * 16 + c]
                    }) {
                        Some(k) => assert!((f64::from(full.prob[k]) - p).abs() < 1e-4 * p),
                        None => unused.push(p),
                    }
                }
            }
            let best = unused.into_iter().fold(0., f64::max);
            assert!(best <= f64::from(full.prob[63]) * 1.0001);
            let chain = grow(15, 16);
            assert_eq!(chain.rows, 16);
            assert!((1..16).all(|r| chain.parent[r] == r as i32 - 1));
        }
    }
}
