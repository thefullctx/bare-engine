//! Launch wrappers for `kernels/muse_glimmer.cu`.
use crate::{CudaError, CudaModule, CudaStream};
use std::ffi::c_void;

/// Rows in the widest verification tile.
pub const STEP_ROWS: usize = 64;

/// A decode tile. Row `r` uses KV slot `pos + r` and RoPE position `pos + depth[r]`;
/// `anc[r][d]` is the row holding its ancestor at depth `d`. Layout of `Step` in
/// `muse_glimmer_decode.cuh`.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Step {
    pub pos: i32,
    pub rows: i32,
    pub base: i32,
    pub keep: i32,
    pub ids: [i32; STEP_ROWS],
    pub parent: [i32; STEP_ROWS],
    pub depth: [i32; STEP_ROWS],
    pub path: [i32; STEP_ROWS],
    pub preds: [i32; STEP_ROWS],
    pub prob: [f32; STEP_ROWS],
    pub anc: [[u8; STEP_ROWS]; STEP_ROWS],
}
impl Default for Step {
    fn default() -> Self {
        let zero = [0; STEP_ROWS];
        Self {
            pos: 0,
            rows: 0,
            base: 0,
            keep: 0,
            ids: zero,
            parent: zero,
            depth: zero,
            path: zero,
            preds: zero,
            prob: [0.; STEP_ROWS],
            anc: [[0; STEP_ROWS]; STEP_ROWS],
        }
    }
}
impl Step {
    pub const IDS: u64 = std::mem::offset_of!(Step, ids) as u64;
    pub const PREDS: u64 = std::mem::offset_of!(Step, preds) as u64;
    pub const BASE: u64 = std::mem::offset_of!(Step, base) as u64;

    /// Waits for `stream`.
    pub fn read(ptr: u64, stream: &CudaStream) -> Result<Self, CudaError> {
        let mut step = Self::default();
        // SAFETY: Step is padding-free plain data and the copy completes before return.
        let bytes = unsafe {
            std::slice::from_raw_parts_mut(
                std::ptr::from_mut(&mut step).cast(),
                std::mem::size_of::<Self>(),
            )
        };
        crate::copy_from_device_on_stream(bytes, ptr, stream)?;
        Ok(step)
    }

    /// Replace the device tile. No queued work may still use it.
    pub fn write(&self, ptr: u64) -> Result<(), CudaError> {
        // SAFETY: Step is padding-free plain data.
        let bytes = unsafe {
            std::slice::from_raw_parts(std::ptr::from_ref(self).cast(), std::mem::size_of::<Self>())
        };
        crate::copy_to_device_sync(ptr, bytes)
    }
}

/// Host inputs of one tile: the kept path of the previous tile at `base`, and a chain of
/// `rows` tokens at `pos`.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Begin {
    pub pos: i32,
    pub rows: i32,
    pub base: i32,
    pub keep: i32,
    pub ids: [i32; STEP_ROWS],
    pub path: [i32; STEP_ROWS],
}

impl Default for Begin {
    fn default() -> Self {
        Self {
            pos: 0,
            rows: 0,
            base: 0,
            keep: 0,
            ids: [0; STEP_ROWS],
            path: [0; STEP_ROWS],
        }
    }
}

/// Up to four matrices with consecutive rows in memory; `end` is cumulative.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Segments {
    pub w: u64,
    pub sc: u64,
    pub out: [u64; 4],
    pub g: [f32; 4],
    pub end: [i32; 4],
    /// Outputs from `split` on use rows `gap` further down.
    pub split: i32,
    pub gap: i32,
}

/// [`Segments`] and the physical order of their weights. Dereferences to the segments.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Projection {
    segments: Segments,
    /// Zero for canonical rows, or [`GROUP`].
    pub group: i32,
}
impl Projection {
    pub fn new(segments: Segments, group: i32) -> Self {
        Self { segments, group }
    }
}
impl From<Segments> for Projection {
    fn from(segments: Segments) -> Self {
        Self::new(segments, 0)
    }
}
impl std::ops::Deref for Projection {
    type Target = Segments;
    fn deref(&self) -> &Segments {
        &self.segments
    }
}
impl std::ops::DerefMut for Projection {
    fn deref_mut(&mut self) -> &mut Segments {
        &mut self.segments
    }
}

/// Destinations of a normalized residual row. Null pointers are skipped.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct NormOut {
    pub w: u64,
    pub out: u64,
    pub tap: u64,
    pub packed: [u64; 2],
    pub global: [f32; 2],
    pub centered: f32,
}

/// Packed inputs, weights and scales of `[gate, up]`, writing BF16 `down` inputs.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct GateUp {
    pub x: [u64; 2],
    pub w: [u64; 2],
    pub sc: [u64; 2],
    pub g: [f32; 2],
    pub k: i32,
    pub n: i32,
    pub out: u64,
}

/// One KV ring in the table read by `commit`.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Ring {
    pub kv: [u64; 2],
    pub capacity: i32,
    /// A `KvFormat`.
    pub format: i32,
}

pub struct MuseGlimmerKernels {
    _module: CudaModule,
    projections: [*mut c_void; 8],
    dp: [*mut c_void; 16],
    /// Canonical, then striped.
    fused: [[*mut c_void; 16]; 2],
    gate_up: [*mut c_void; 16],
    projection16: *mut c_void,
    embed_norm: *mut c_void,
    residual_norm: *mut c_void,
    edited_residual_norm: *mut c_void,
    step_qkv: *mut c_void,
    step_att: *mut c_void,
    step_att1: *mut c_void,
    begin_step: *mut c_void,
    commit_step: *mut c_void,
    draft_heads: *mut c_void,
    /// Canonical, then striped.
    draft_mlp: [*mut c_void; 2],
    draft_tree: *mut c_void,
    draft_embed: *mut c_void,
    prefill: prefill::Kernels,
    wide_verify: wide_verify::Kernels,
    stripes: stripes::Kernels,
    pack_int: *mut c_void,
    norm_fast: *mut c_void,
    draft_att: *mut c_void,
    draft_logits: *mut c_void,
    winners: *mut c_void,
    norm: *mut c_void,
    quantize: *mut c_void,
    swiglu: *mut c_void,
    qkv: *mut c_void,
    attention: *mut c_void,
    logits: *mut c_void,
}

// SAFETY: immutable function handles are owned by the module and can be
// launched on another thread after making the CUDA context current.
unsafe impl Send for MuseGlimmerKernels {}

#[test]
fn muse_glimmer_rejects_projection_index_overflow_before_launch() {
    // Keep channels tile-aligned so that shape validation alone can't pass this test.
    for rows in [32, 64, 128, 512] {
        for packed in [false, true] {
            assert!(MuseGlimmerKernels::check_projection(65536, 524288, rows, packed).is_err());
            // The staged launch uses one grid.y block per 16 or 32 channels.
            let channels = if packed { 32 } else { 16 };
            assert!(
                MuseGlimmerKernels::check_projection(512, 65536 * channels, rows, packed).is_err()
            );
        }
    }
    assert!(MuseGlimmerKernels::check_projection(512, 32, u32::MAX - 31, true).is_err());
    assert!(MuseGlimmerKernels::check_projection(512, 1 << 27, 32, true).is_err());
    assert!(MuseGlimmerKernels::check_projection(1 << 27, 32, 32, true).is_err());
}

/// Output channels per warp; `channels` in `muse_glimmer_decode.cuh`.
fn channels(rows: u32) -> u32 {
    match rows {
        1 => 1,
        2..=6 => 2,
        _ => 4,
    }
}

/// Returns the number of output channels.
fn check_segments(m: &Projection, k: i32, rows: u32) -> i32 {
    assert!((1..=16).contains(&rows));
    segment_outputs(m, k, 16).expect("invalid segments")
}

/// The number of output channels, or `None` if up to `rows` rows can't be indexed.
fn segment_outputs(m: &Projection, k: i32, rows: i32) -> Option<i32> {
    let n = m.end.iter().copied().max().unwrap_or(0);
    let aligned = k > 0 && k % 16 == 0 && n > 0 && m.end.iter().all(|end| end % 8 == 0);
    let last = if n > m.split {
        n.checked_add(m.gap)?
    } else {
        n
    };
    (k / 16).checked_mul(last)?;
    k.max(n).checked_mul(rows)?;
    // Tiles of eight channels stay within a group.
    let striped = m.group == GROUP && k % 256 == 0 && m.gap % 8 == 0;
    (aligned && (m.group == 0 || striped)).then_some(n)
}

macro_rules! launch {
    ($f:expr,$stream:expr,$x:expr,$y:expr,$threads:expr,$($arg:ident),+) => {
        launch!(smem 0; $f,$stream,$x,$y,$threads,$($arg),+)
    };
    (smem $smem:expr; $f:expr,$stream:expr,$x:expr,$y:expr,$threads:expr,$($arg:ident),+) => {{
        let mut params=[$(std::ptr::addr_of!($arg).cast_mut().cast::<c_void>()),+];
        // SAFETY: the driver copies these arguments during launch. Types and
        // order match the corresponding extern "C" kernel.
        crate::check(unsafe {crate::ffi::cuLaunchKernel($f,$x,$y,1,$threads,1,1,$smem,
            $stream.raw(),params.as_mut_ptr(),std::ptr::null_mut())},stringify!($f))
    }};
}
mod prefill;
mod stripes;
mod wide_verify;
pub use prefill::{Attention, FastProjection, KvFormat};
pub use stripes::{MlpLayout, GROUP};
pub use wide_verify::WIDE_STEP_ROWS;

impl MuseGlimmerKernels {
    pub fn load() -> Result<Self, CudaError> {
        let module = CudaModule::from_cubin(include_bytes!(concat!(
            env!("OUT_DIR"),
            "/muse_glimmer.cubin"
        )))?;
        let get = |name: &str| module.function(name).map(|f| f.raw());
        fn widths<const N: usize>(
            get: impl Fn(&str) -> Result<*mut c_void, CudaError>,
            prefix: &str,
        ) -> Result<[*mut c_void; N], CudaError> {
            let mut funcs = [std::ptr::null_mut(); N];
            for (i, dst) in funcs.iter_mut().enumerate() {
                *dst = get(&format!("{prefix}{}", i + 1))?;
            }
            Ok(funcs)
        }
        Ok(Self {
            projections: widths(get, "projection")?,
            dp: widths(get, "dp")?,
            fused: [widths(get, "fused")?, widths(get, "striped_fused")?],
            gate_up: widths(get, "gate_up")?,
            projection16: get("projection16")?,
            embed_norm: get("embed_norm")?,
            residual_norm: get("residual_norm")?,
            edited_residual_norm: get("edited_residual_norm")?,
            step_qkv: get("step_qkv")?,
            step_att: get("step_att")?,
            step_att1: get("step_att1")?,
            begin_step: get("begin_step")?,
            commit_step: get("commit_step")?,
            draft_heads: get("draft_heads")?,
            draft_mlp: [get("draft_mlp16")?, get("striped_draft_mlp16")?],
            draft_tree: get("draft_tree")?,
            draft_embed: get("draft_embed")?,
            prefill: prefill::Kernels::load(&module)?,
            wide_verify: wide_verify::Kernels::load(&module)?,
            stripes: stripes::Kernels::load(&module)?,
            pack_int: get("pack_int")?,
            norm_fast: get("norm_fast")?,
            draft_att: get("draft_att")?,
            draft_logits: get("draft_logits")?,
            winners: get("winners")?,
            norm: get("mg_norm")?,
            quantize: get("mg_quantize")?,
            swiglu: get("mg_swiglu")?,
            qkv: get("mg_qkv")?,
            attention: get("fast_att")?,
            logits: get("mg_logits")?,
            _module: module,
        })
    }

    fn check_projection(k: i32, n: i32, rows: u32, packed: bool) -> Result<(), CudaError> {
        // Tiles of 32-row blocks use the staged kernels in muse_glimmer_prefill.cuh.
        let wide = prefill::is_wide(rows);
        let group = if wide { 512 } else { 16 };
        let outputs = if wide { 16 << u32::from(packed) } else { 8 };
        let narrow = matches!(rows, 1..=8 | 16) || packed && matches!(rows, 9..=15);
        if !(wide || narrow) || k <= 0 || k % group != 0 || n <= 0 || n % outputs != 0 {
            return Err(CudaError {
                code: -1,
                name: "SHAPE".into(),
                message: format!("expected 1..=8, 16 or a multiple of 32 rows, k multiple of {group}, n multiple of {outputs} (rows={rows}, k={k}, n={n})"),
                op: "muse_glimmer_projection",
            });
        }
        // CUDA indexes rows and packed weights with signed ints. Staged
        // projections also launch one grid.y block per output tile.
        if rows > (i32::MAX / k.max(n)) as u32
            || wide && n / outputs > 65535
            || (k / 16).checked_mul(n).is_none()
            || (n as u32).checked_mul(32).is_none()
        {
            return Err(CudaError {
                code: -1,
                name: "SHAPE".into(),
                message: format!("projection index overflow (rows={rows}, k={k}, n={n})"),
                op: "muse_glimmer_projection",
            });
        }
        Ok(())
    }

    /// `packed` expects the layout produced by `pack_int` for the same row count.
    /// Wide BF16 tiles expect the layout produced by `pack_wide`.
    pub fn projection(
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
    ) -> Result<(), CudaError> {
        Self::check_projection(k, n, rows, packed)?;
        if prefill::is_wide(rows) {
            return self
                .prefill
                .project(s, x, w, sc, g, k, n, y, rows, packed, 0);
        }
        let blocks = n as u32 / 8;
        let threads = 256 / channels(rows);
        let f = match (packed, rows) {
            (true, _) => self.dp[rows as usize - 1],
            (false, 16) => self.projection16,
            (false, _) => self.projections[rows as usize - 1],
        };
        launch!(f, s, blocks, 1, threads, x, w, sc, g, k, n, y)
    }

    pub fn pack_int(
        &self,
        s: &CudaStream,
        x: u64,
        out: u64,
        k: u32,
        rows: u32,
        global: f32,
    ) -> Result<(), CudaError> {
        let n = k.checked_mul(rows).unwrap_or(0);
        let wide = prefill::is_wide(rows);
        let group = if wide { 512 } else { 16 };
        if !(wide || (1..=16).contains(&rows))
            || !k.is_multiple_of(group)
            || !(1..=i32::MAX as u32).contains(&n)
            || !n.is_multiple_of(256)
        {
            return Err(CudaError {
                code: -1,
                name: "SHAPE".into(),
                message: format!("invalid activation tile (rows={rows}, k={k})"),
                op: "muse_glimmer_pack_int",
            });
        }
        if wide {
            return self.prefill.pack_int(s, x, out, k, n, global);
        }
        launch!(self.pack_int, s, n / 256, 1, 256, x, out, n, global)
    }

    /// Sibling matrices sharing `x`, at any width up to 16 rows. Output `i` holds
    /// `[rows, end[i] - end[i - 1]]` values, bit-identical to separate `projection` calls.
    pub fn fused(
        &self,
        s: &CudaStream,
        x: u64,
        m: impl Into<Projection>,
        k: i32,
        rows: u32,
    ) -> Result<(), CudaError> {
        let m = m.into();
        let n = check_segments(&m, k, rows);
        let striped = m.group != 0;
        let f = self.fused[usize::from(striped)][rows as usize - 1];
        let threads = if striped && rows == 1 {
            64
        } else {
            256 / channels(rows)
        };
        launch!(f, s, n as u32 / 8, 1, threads, x, m, k)
    }

    /// `[gate, up] + SwiGLU`, bit-identical to the separate launches.
    pub fn gate_up(&self, s: &CudaStream, m: GateUp, rows: u32) -> Result<(), CudaError> {
        assert!((1..=16).contains(&rows) && m.k > 0 && m.k % 16 == 0 && m.n > 0 && m.n % 16 == 0);
        let f = self.gate_up[rows as usize - 1];
        let channels = if rows <= 12 { 4 } else { 8 };
        launch!(f, s, m.n as u32 / channels, 1, 128, m)
    }

    /// Embed IDs from a device array, or `tokens` when `device` is zero.
    pub fn embed_norm(
        &self,
        s: &CudaStream,
        device: u64,
        tokens: [i32; 32],
        w: u64,
        sc: u64,
        global: f32,
        x: u64,
        out: NormOut,
        rows: u32,
    ) -> Result<(), CudaError> {
        launch!(
            self.embed_norm,
            s,
            rows,
            1,
            832,
            device,
            tokens,
            w,
            sc,
            global,
            x,
            out
        )
    }

    /// Post-norm `branch`, add it to the residual `x`, then pre-norm the sum into `out`.
    pub fn residual_norm(
        &self,
        s: &CudaStream,
        branch: u64,
        post: u64,
        x: u64,
        out: NormOut,
        rows: u32,
    ) -> Result<(), CudaError> {
        launch!(self.residual_norm, s, rows, 1, 832, branch, post, x, out)
    }

    /// Apply `branch -= v * (strength * dot(v, branch))` in FP32 before post-norm.
    /// `pair` points to 6656 device floats for `v` followed by one float for strength.
    pub fn edited_residual_norm(
        &self,
        s: &CudaStream,
        branch: u64,
        post: u64,
        x: u64,
        out: NormOut,
        rows: u32,
        pair: u64,
    ) -> Result<(), CudaError> {
        launch!(
            self.edited_residual_norm,
            s,
            rows,
            1,
            832,
            branch,
            post,
            x,
            out,
            pair
        )
    }

    pub fn begin(&self, s: &CudaStream, step: u64, begin: Begin) -> Result<(), CudaError> {
        launch!(self.begin_step, s, 1, 1, STEP_ROWS as u32, step, begin)
    }

    /// Move the kept path of a tile in every ring and in its
    /// `[STEP_ROWS, 5, 6656]` taps.
    pub fn commit(
        &self,
        s: &CudaStream,
        step: u64,
        rings: u64,
        layers: i32,
        taps: u64,
    ) -> Result<(), CudaError> {
        let blocks = 2 * layers as u32 + if taps == 0 { 0 } else { 5 * 6656 / 256 };
        launch!(
            self.commit_step,
            s,
            blocks,
            1,
            256,
            step,
            rings,
            layers,
            taps
        )
    }

    /// Normalize the Q, K and V rows of a [`Step`] and append K and V.
    pub fn step_qkv(
        &self,
        s: &CudaStream,
        q: u64,
        k: u64,
        v: u64,
        keys: u64,
        values: u64,
        step: u64,
        cap: u32,
        theta: f32,
        rows: u32,
    ) -> Result<(), CudaError> {
        launch!(self.step_qkv, s, 34, rows, 32, q, k, v, keys, values, step, cap, theta)
    }

    /// `step_qkv`, then gated attention. The reference for `gqa_attention`.
    pub fn step_attention(
        &self,
        s: &CudaStream,
        q: u64,
        k: u64,
        v: u64,
        keys: u64,
        values: u64,
        gate: u64,
        out: u64,
        step: u64,
        cap: u32,
        theta: f32,
        window: u32,
        rows: u32,
    ) -> Result<(), CudaError> {
        self.step_qkv(s, q, k, v, keys, values, step, cap, theta, rows)?;
        let (f, blocks) = if rows == 1 {
            (self.step_att1, 16)
        } else {
            (self.step_att, 8)
        };
        launch!(f, s, blocks, rows, 256, q, keys, values, gate, out, step, cap, window)
    }

    /// Normalize and rotate `heads` draft heads per row: queries in place, or keys and
    /// values into their rings. `base` optionally points at a device position.
    pub fn draft_heads(
        &self,
        s: &CudaStream,
        x: u64,
        w: u64,
        v: u64,
        keys: u64,
        values: u64,
        cap: i32,
        base: u64,
        pos: i32,
        heads: u32,
        rows: u32,
    ) -> Result<(), CudaError> {
        launch!(
            self.draft_heads,
            s,
            heads,
            rows,
            32,
            x,
            w,
            v,
            keys,
            values,
            cap,
            base,
            pos
        )
    }
    pub fn draft_att(
        &self,
        s: &CudaStream,
        q: u64,
        k: u64,
        v: u64,
        out: u64,
        step: u64,
        cap: i32,
        window: i32,
        rows: u32,
    ) -> Result<(), CudaError> {
        launch!(
            self.draft_att,
            s,
            8,
            rows,
            256,
            q,
            k,
            v,
            out,
            step,
            cap,
            window
        )
    }
    /// W4A16 gate, up and SwiGLU for sixteen rows. `group` is zero or [`GROUP`].
    pub fn draft_mlp(
        &self,
        s: &CudaStream,
        x: u64,
        w: [u64; 2],
        sc: [u64; 2],
        g: [f32; 2],
        k: i32,
        n: i32,
        out: u64,
        group: i32,
    ) -> Result<(), CudaError> {
        assert!(group == 0 || group == GROUP);
        let ([wg, wu], [sg, su], [gg, gu]) = (w, sc, g);
        launch!(
            self.draft_mlp[usize::from(group != 0)],
            s,
            n as u32 / 2,
            1,
            32,
            x,
            wg,
            wu,
            sg,
            su,
            gg,
            gu,
            k,
            n,
            out
        )
    }
    /// Grow a tile from its anchor. `chain` limits it to one greedy chain; zero builds a tree
    /// of up to `budget` rows, in order of falling probability.
    pub fn draft_tree(
        &self,
        s: &CudaStream,
        step: u64,
        top_ids: u64,
        top_vals: u64,
        hidden: u64,
        pred: u64,
        succ: u64,
        vocab: i32,
        split: i32,
        gap: i32,
        chain: i32,
        budget: i32,
        exact: bool,
    ) -> Result<(), CudaError> {
        assert!((0..STEP_ROWS as i32).contains(&chain));
        assert!((2..=STEP_ROWS as i32).contains(&budget));
        // The narrow EXACT tree benefits from keeping more alternative paths.
        let sharpness: f32 = if exact { 0.6 } else { 0.7 };
        launch!(
            self.draft_tree,
            s,
            1,
            1,
            256,
            step,
            top_ids,
            top_vals,
            hidden,
            pred,
            succ,
            vocab,
            split,
            gap,
            chain,
            budget,
            sharpness
        )
    }
    /// Embed the anchor of `step` followed by `rows - 1` mask tokens.
    pub fn draft_embed(
        &self,
        s: &CudaStream,
        step: u64,
        mask: i32,
        w: u64,
        sc: u64,
        global: f32,
        out: u64,
        rows: u32,
    ) -> Result<(), CudaError> {
        launch!(
            self.draft_embed,
            s,
            13,
            rows,
            256,
            step,
            mask,
            w,
            sc,
            global,
            out
        )
    }
    pub fn draft_logits(&self, s: &CudaStream, x: u64, out: u64, n: u32) -> Result<(), CudaError> {
        launch!(self.draft_logits, s, n.div_ceil(256), 1, 256, x, out, n)
    }
    /// Target argmax per row of raw BF16 head outputs.
    pub fn winners(
        &self,
        s: &CudaStream,
        x: u64,
        out: u64,
        n: u32,
        rows: u32,
    ) -> Result<(), CudaError> {
        launch!(self.winners, s, rows, 1, 1024, x, out, n)
    }

    pub fn norm(
        &self,
        s: &CudaStream,
        x: u64,
        w: u64,
        out: u64,
        width: u32,
        rows: u32,
        eps: f32,
        centered: bool,
        residual: bool,
    ) -> Result<(), CudaError> {
        let centered = i32::from(centered);
        let residual = i32::from(residual);
        let f = if width == 6656 {
            self.norm_fast
        } else {
            self.norm
        };
        launch!(f, s, rows, 1, 256, x, w, out, width, eps, centered, residual)
    }
    pub fn quantize(
        &self,
        s: &CudaStream,
        x: u64,
        out: u64,
        n: u32,
        global: f32,
    ) -> Result<(), CudaError> {
        launch!(self.quantize, s, n.div_ceil(256), 1, 256, x, out, n, global)
    }
    pub fn swiglu(&self, s: &CudaStream, gate: u64, up: u64, rows: u32) -> Result<(), CudaError> {
        launch!(self.swiglu, s, rows * (19968 / 256), 1, 256, gate, up)
    }
    pub fn qkv(
        &self,
        s: &CudaStream,
        q: u64,
        k: u64,
        v: u64,
        keys: u64,
        values: u64,
        pos: u32,
        capacity: u32,
        theta: f32,
        rows: u32,
    ) -> Result<(), CudaError> {
        launch!(self.qkv, s, 34, rows, 32, q, k, v, keys, values, pos, capacity, theta)
    }
    pub fn attention(
        &self,
        s: &CudaStream,
        q: u64,
        keys: u64,
        values: u64,
        gate: u64,
        out: u64,
        pos: u32,
        capacity: u32,
        window: u32,
        rows: u32,
    ) -> Result<(), CudaError> {
        launch!(
            self.attention,
            s,
            8,
            rows,
            256,
            q,
            keys,
            values,
            gate,
            out,
            pos,
            capacity,
            window
        )
    }
    pub fn logits(&self, s: &CudaStream, x: u64, out: u64, n: u32) -> Result<(), CudaError> {
        launch!(self.logits, s, n.div_ceil(256), 1, 256, x, out, n)
    }
}
