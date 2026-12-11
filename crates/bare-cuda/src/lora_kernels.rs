//! BF16 LoRA side-branch kernels (`kernels/lora.cu`): `y += scale * (B (A x) + bias)`.
//!
//! Every launch takes a **device** pointer to a [`GpuLoraLinearSlot`] (one entry of an
//! engine's `d_active_lora` table), so a CUDA graph captures a fixed address and switching
//! adapters is a host -> device copy of the table: no recapture. A slot with `rank == 0`
//! makes the kernels exit immediately (bit-identical to not launching), except the
//! [`LoraOut::Bf16Write`] mode, which writes zeros so a pre-activation delta scratch is
//! never stale.
//!
//! * `M <= 8` (decode / verify): row-independent shrink GEMV into an f32 `[8, 128]` scratch
//!   and expand GEMV; row 0 at `M = 1` is bit-identical to row 0 at `M = 8`.
//! * `M > 8` (prefill): two BF16 tensor-core passes through a BF16 `[M, 128]` scratch.
//! * Static merge: `W += scale * B A` into BF16 or rowwise-E4M3 weights.

use std::ffi::c_void;

use crate::{CudaError, CudaModule, CudaStream};

pub const LORA_CUBIN: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/lora.cubin"));

/// Largest supported rank (row stride of the `tmp` scratch buffers).
pub const LORA_MAX_RANK: usize = 128;
/// Rows handled by the decode / verify GEMV path.
pub const LORA_MAX_DECODE_M: usize = 8;
/// Largest `K` accepted by the rowwise-FP8 merge kernel.
pub const LORA_MERGE_FP8_MAX_K: usize = 64 * 256;

/// Device descriptor of one LoRA-adapted linear (layout shared with `lora.cu`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct GpuLoraLinearSlot {
    /// `[r_pad, in_features]` BF16 row-major (0 when inactive).
    pub a_ptr: u64,
    /// `[out_rows, r_pad]` BF16 row-major (0 when inactive).
    pub b_ptr: u64,
    /// `[out_rows]` BF16 `lora_B.bias` (0 when absent).
    pub bias_ptr: u64,
    /// 0 = inactive, else `1..=128`; `r_pad = (rank + 15) & !15`.
    pub rank: i32,
    pub in_features: i32,
    /// Destination channel offset inside `y`.
    pub row_offset: i32,
    pub out_rows: i32,
    /// Row stride of `y` (elements).
    pub ld_out: i32,
    pub scale: f32,
}

const _: () = assert!(std::mem::size_of::<GpuLoraLinearSlot>() == 48);

impl GpuLoraLinearSlot {
    /// An inactive slot that still carries the hook geometry (used by the write mode).
    pub fn inactive(in_features: usize, row_offset: usize, out_rows: usize, ld_out: usize) -> Self {
        Self {
            in_features: in_features as i32,
            row_offset: row_offset as i32,
            out_rows: out_rows as i32,
            ld_out: ld_out as i32,
            ..Self::default()
        }
    }

    pub fn r_pad(&self) -> usize {
        pad_rank(self.rank.max(0) as usize)
    }
}

/// Rank padded to the 16-wide MMA K step.
pub fn pad_rank(r: usize) -> usize {
    (r + 15) & !15
}

/// Raw bytes of a slot table (for the host -> device copy).
pub fn slots_as_bytes(slots: &[GpuLoraLinearSlot]) -> &[u8] {
    // SAFETY: `GpuLoraLinearSlot` is `repr(C)`, 48 bytes, made of u64 / i32 / f32 without
    // padding; the view is read-only and lives as long as `slots`.
    unsafe { std::slice::from_raw_parts(slots.as_ptr().cast(), std::mem::size_of_val(slots)) }
}

/// Device descriptor of one routed-expert LoRA hook (layout shared with `lora.cu`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct GpuLoraMoeSlot {
    /// `[E_a, r_pad, in_features]` BF16 (0 when inactive).
    pub a_ptr: u64,
    /// `[E_b, out_rows, r_pad]` BF16 (0 when inactive).
    pub b_ptr: u64,
    /// Elements between expert slices of `A` / `B` (0 = one slice broadcast to all experts).
    pub a_expert_stride: i64,
    pub b_expert_stride: i64,
    pub rank: i32,
    pub in_features: i32,
    pub row_offset: i32,
    pub out_rows: i32,
    pub ld_out: i32,
    pub topk: i32,
    pub scale: f32,
    pub _pad: i32,
}

const _: () = assert!(std::mem::size_of::<GpuLoraMoeSlot>() == 64);

impl GpuLoraMoeSlot {
    pub fn inactive(
        in_features: usize,
        row_offset: usize,
        out_rows: usize,
        ld_out: usize,
        topk: usize,
    ) -> Self {
        Self {
            in_features: in_features as i32,
            row_offset: row_offset as i32,
            out_rows: out_rows as i32,
            ld_out: ld_out as i32,
            topk: topk as i32,
            ..Self::default()
        }
    }
}

/// Raw bytes of a MoE slot table.
pub fn moe_slots_as_bytes(slots: &[GpuLoraMoeSlot]) -> &[u8] {
    // SAFETY: `GpuLoraMoeSlot` is `repr(C)`, 64 bytes of u64 / i64 / i32 / f32 without padding.
    unsafe { std::slice::from_raw_parts(slots.as_ptr().cast(), std::mem::size_of_val(slots)) }
}

/// Per-row adapter indirection of a multi-lane batch: row `m` uses
/// `all_slots[rows[m] * stride + hook]` (`rows`: device `[M] u32`, 0 = base).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RowAdapters {
    pub rows: u64,
    pub all_slots: u64,
    pub stride: usize,
    pub hook: usize,
}

/// How a routed-expert LoRA expand writes `y`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MoeOut {
    /// `y[p] = bf16(y[p] + scale acc_p)` per `(token, k)` slot `p`.
    PairAdd,
    /// `y[p] = bf16(scale acc_p)` (zeros for inactive rows).
    PairWrite,
    /// `y[t] = bf16(y[t] + scale sum_k acc_{t topk + k})`, ascending `k`.
    TopkSumAdd,
}

impl MoeOut {
    fn code(self) -> i32 {
        match self {
            MoeOut::PairAdd => 0,
            MoeOut::PairWrite => 2,
            MoeOut::TopkSumAdd => 3,
        }
    }
}

/// How the expand stage writes `y`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LoraOut {
    /// `y = bf16(float(y) + scale * acc)` (BF16 activations).
    Bf16Add,
    /// `y += scale * acc` (f32 logits).
    F32Add,
    /// `y = bf16(scale * acc)` (zeros when inactive).
    Bf16Write,
}

impl LoraOut {
    fn code(self) -> i32 {
        match self {
            LoraOut::Bf16Add => 0,
            LoraOut::F32Add => 1,
            LoraOut::Bf16Write => 2,
        }
    }
}

/// Scratch for [`LoraKernels::apply`]: f32 `[8, 128]` and BF16 `[max_rows, 128]`.
#[derive(Clone, Copy, Debug)]
pub struct LoraScratch {
    pub tmp_f32: u64,
    pub tmp_bf16: u64,
    pub max_rows: usize,
}

impl LoraScratch {
    pub fn f32_bytes() -> usize {
        LORA_MAX_DECODE_M * LORA_MAX_RANK * 4
    }
    pub fn bf16_bytes(max_rows: usize) -> usize {
        max_rows * LORA_MAX_RANK * 2
    }
}

#[derive(Clone, Copy)]
enum Arg {
    P(u64),
    I(i32),
    L(i64),
    F(f32),
}

impl Arg {
    fn ptr(&mut self) -> *mut c_void {
        match self {
            Arg::P(v) => v as *mut u64 as *mut c_void,
            Arg::I(v) => v as *mut i32 as *mut c_void,
            Arg::L(v) => v as *mut i64 as *mut c_void,
            Arg::F(v) => v as *mut f32 as *mut c_void,
        }
    }
}

fn cdiv(a: usize, b: usize) -> u32 {
    a.div_ceil(b) as u32
}

fn bad(msg: String) -> CudaError {
    CudaError {
        code: 1,
        name: String::from("CUDA_ERROR_INVALID_VALUE"),
        message: msg,
        op: "lora_kernels",
    }
}

pub struct LoraKernels {
    _module: CudaModule,
    shrink: *mut c_void,
    expand: *mut c_void,
    pre_shrink: *mut c_void,
    pre_expand: *mut c_void,
    merge_bf16: *mut c_void,
    merge_fp8: *mut c_void,
    shrink_rows: *mut c_void,
    expand_rows: *mut c_void,
    moe_shrink: *mut c_void,
    moe_expand: *mut c_void,
}

// SAFETY: the module is owned and immutable; function handles are looked up once and stay
// valid until the module unloads on drop. Driver launches are thread-safe.
unsafe impl Send for LoraKernels {}
unsafe impl Sync for LoraKernels {}

impl LoraKernels {
    pub fn load() -> Result<Self, CudaError> {
        let module = CudaModule::from_cubin(LORA_CUBIN)?;
        let get = |name: &str| module.function(name).map(|f| f.raw());
        Ok(Self {
            shrink: get("lora_shrink_gemv_f32")?,
            expand: get("lora_expand_gemv")?,
            pre_shrink: get("lora_prefill_shrink_mma")?,
            pre_expand: get("lora_prefill_expand_mma")?,
            merge_bf16: get("lora_merge_bf16")?,
            merge_fp8: get("lora_merge_fp8_rowwise")?,
            shrink_rows: get("lora_shrink_gemv_rows_f32")?,
            expand_rows: get("lora_expand_gemv_rows")?,
            moe_shrink: get("lora_moe_shrink_f32")?,
            moe_expand: get("lora_moe_expand")?,
            _module: module,
        })
    }

    fn launch<const N: usize>(
        &self,
        func: *mut c_void,
        grid: (u32, u32, u32),
        block: u32,
        stream: &CudaStream,
        mut args: [Arg; N],
    ) -> Result<(), CudaError> {
        if grid.0 == 0 || grid.1 == 0 || grid.2 == 0 {
            return Ok(());
        }
        let mut ptrs = [std::ptr::null_mut::<c_void>(); N];
        for (p, a) in ptrs.iter_mut().zip(args.iter_mut()) {
            *p = a.ptr();
        }
        // SAFETY: `func` is a live handle of the owned module; `ptrs` points at `args`, which
        // outlive the call and match the kernel's parameter list.
        let code = unsafe {
            crate::ffi::cuLaunchKernel(
                func,
                grid.0,
                grid.1,
                grid.2,
                block,
                1,
                1,
                0,
                stream.raw(),
                ptrs.as_mut_ptr(),
                std::ptr::null_mut(),
            )
        };
        if code == crate::ffi::CUDA_SUCCESS {
            Ok(())
        } else {
            Err(CudaError {
                code,
                name: format!("CUresult({code})"),
                message: String::from("lora kernel launch failed"),
                op: "cuLaunchKernel",
            })
        }
    }

    /// `tmp_f32[m, j] = x_m . A_j` for `m < M <= 8`, `j < rank <= r_max`.
    pub fn shrink_gemv(
        &self,
        stream: &CudaStream,
        slot_dev: u64,
        x: u64,
        ldx: usize,
        tmp_f32: u64,
        m: usize,
        r_max: usize,
    ) -> Result<(), CudaError> {
        if m > LORA_MAX_DECODE_M {
            return Err(bad(format!("lora shrink GEMV takes M <= 8, got {m}")));
        }
        self.launch(
            self.shrink,
            (cdiv(r_max, 8), 1, 1),
            256,
            stream,
            [
                Arg::P(slot_dev),
                Arg::P(x),
                Arg::L(ldx as i64),
                Arg::P(tmp_f32),
                Arg::I(m as i32),
            ],
        )
    }

    /// `y[m, off + n] (+)= scale * (tmp_m . B_n + bias_n)` for `n < out_rows <= n_max`.
    pub fn expand_gemv(
        &self,
        stream: &CudaStream,
        slot_dev: u64,
        tmp_f32: u64,
        y: u64,
        m: usize,
        n_max: usize,
        out: LoraOut,
    ) -> Result<(), CudaError> {
        if m > LORA_MAX_DECODE_M {
            return Err(bad(format!("lora expand GEMV takes M <= 8, got {m}")));
        }
        self.launch(
            self.expand,
            (cdiv(n_max, 256), 1, 1),
            256,
            stream,
            [
                Arg::P(slot_dev),
                Arg::P(tmp_f32),
                Arg::P(y),
                Arg::I(m as i32),
                Arg::I(out.code()),
            ],
        )
    }

    /// Tensor-core prefill: `tmp_bf16 = bf16(X A^T)`, then `y (+)= scale (tmp B^T + bias)`.
    pub fn prefill_mma(
        &self,
        stream: &CudaStream,
        slot_dev: u64,
        x: u64,
        ldx: usize,
        tmp_bf16: u64,
        y: u64,
        m: usize,
        r_max: usize,
        n_max: usize,
        out: LoraOut,
    ) -> Result<(), CudaError> {
        let gy = cdiv(m, 64);
        self.launch(
            self.pre_shrink,
            (cdiv(pad_rank(r_max), 64), gy, 1),
            128,
            stream,
            [
                Arg::P(slot_dev),
                Arg::P(x),
                Arg::L(ldx as i64),
                Arg::P(tmp_bf16),
                Arg::I(m as i32),
            ],
        )?;
        self.launch(
            self.pre_expand,
            (cdiv(n_max, 64), gy, 1),
            128,
            stream,
            [
                Arg::P(slot_dev),
                Arg::P(tmp_bf16),
                Arg::P(y),
                Arg::I(m as i32),
                Arg::I(out.code()),
            ],
        )
    }

    /// Dispatches `M <= 8` to the GEMV pair and larger `M` to the tensor-core pair.
    pub fn apply(
        &self,
        stream: &CudaStream,
        slot_dev: u64,
        x: u64,
        ldx: usize,
        y: u64,
        m: usize,
        r_max: usize,
        n_max: usize,
        out: LoraOut,
        scratch: &LoraScratch,
    ) -> Result<(), CudaError> {
        if m == 0 || r_max == 0 {
            return Ok(());
        }
        if r_max > LORA_MAX_RANK {
            return Err(bad(format!("LoRA rank {r_max} exceeds {LORA_MAX_RANK}")));
        }
        if m <= LORA_MAX_DECODE_M {
            self.shrink_gemv(stream, slot_dev, x, ldx, scratch.tmp_f32, m, r_max)?;
            self.expand_gemv(stream, slot_dev, scratch.tmp_f32, y, m, n_max, out)
        } else {
            if m > scratch.max_rows {
                return Err(bad(format!(
                    "LoRA prefill of {m} rows exceeds the {} row scratch",
                    scratch.max_rows
                )));
            }
            self.prefill_mma(
                stream,
                slot_dev,
                x,
                ldx,
                scratch.tmp_bf16,
                y,
                m,
                r_max,
                n_max,
                out,
            )
        }
    }

    /// [`Self::apply`] for a multi-lane batch (`M <= 8`): row `m` reads its own adapter slot
    /// through `sel` (rank 0 rows add nothing; write mode writes zeros).
    #[allow(clippy::too_many_arguments)]
    pub fn apply_rows(
        &self,
        stream: &CudaStream,
        sel: &RowAdapters,
        x: u64,
        ldx: usize,
        y: u64,
        m: usize,
        r_max: usize,
        n_max: usize,
        out: LoraOut,
        scratch: &LoraScratch,
    ) -> Result<(), CudaError> {
        if m == 0 {
            return Ok(());
        }
        if m > LORA_MAX_DECODE_M || r_max > LORA_MAX_RANK {
            return Err(bad(format!(
                "per-row LoRA takes M <= 8 / rank <= 128, got M {m} rank {r_max}"
            )));
        }
        let head = [
            Arg::P(sel.all_slots),
            Arg::P(sel.rows),
            Arg::I(sel.stride as i32),
            Arg::I(sel.hook as i32),
        ];
        if r_max > 0 {
            self.launch(
                self.shrink_rows,
                (cdiv(r_max, 8), m as u32, 1),
                256,
                stream,
                [
                    head[0],
                    head[1],
                    head[2],
                    head[3],
                    Arg::P(x),
                    Arg::L(ldx as i64),
                    Arg::P(scratch.tmp_f32),
                    Arg::I(m as i32),
                ],
            )?;
        }
        self.launch(
            self.expand_rows,
            (cdiv(n_max, 256), m as u32, 1),
            256,
            stream,
            [
                head[0],
                head[1],
                head[2],
                head[3],
                Arg::P(scratch.tmp_f32),
                Arg::P(y),
                Arg::I(m as i32),
                Arg::I(out.code()),
            ],
        )
    }

    /// Routed-expert LoRA over the `n_tok * topk` (token, k) slots of `topk_ids` (`[n_tok,
    /// topk]` i32): `single` is the device slot (ignored when `sel` is given, whose `rows`
    /// index tokens). `x_per_pair`: the input row is the slot (`[n_tok * topk, K]`) instead
    /// of the token (`[n_tok, K]`). `tmp_f32` holds `[n_tok * topk, 128]` f32.
    #[allow(clippy::too_many_arguments)]
    pub fn moe_apply(
        &self,
        stream: &CudaStream,
        single: u64,
        sel: Option<&RowAdapters>,
        x: u64,
        ldx: usize,
        x_per_pair: bool,
        topk_ids: u64,
        topk: usize,
        n_tok: usize,
        y: u64,
        r_max: usize,
        n_max: usize,
        out: MoeOut,
        tmp_f32: u64,
    ) -> Result<(), CudaError> {
        if n_tok == 0 {
            return Ok(());
        }
        if topk == 0 || topk > LORA_MAX_DECODE_M || r_max > LORA_MAX_RANK {
            return Err(bad(format!(
                "MoE LoRA takes topk 1..=8 / rank <= 128, got {topk} / {r_max}"
            )));
        }
        let pairs = n_tok * topk;
        if pairs > 65535 {
            return Err(bad(format!(
                "MoE LoRA launch of {pairs} slots exceeds the grid"
            )));
        }
        let (all, rows, stride, hook) =
            sel.map_or((0, 0, 0, 0), |s| (s.all_slots, s.rows, s.stride, s.hook));
        let head = [
            Arg::P(single),
            Arg::P(all),
            Arg::P(rows),
            Arg::I(stride as i32),
            Arg::I(hook as i32),
        ];
        if r_max > 0 {
            self.launch(
                self.moe_shrink,
                (cdiv(r_max, 8), pairs as u32, 1),
                256,
                stream,
                [
                    head[0],
                    head[1],
                    head[2],
                    head[3],
                    head[4],
                    Arg::P(x),
                    Arg::L(ldx as i64),
                    Arg::I(x_per_pair as i32),
                    Arg::P(topk_ids),
                    Arg::I(topk as i32),
                    Arg::P(tmp_f32),
                ],
            )?;
        }
        let n_rows = if out == MoeOut::TopkSumAdd {
            n_tok
        } else {
            pairs
        };
        self.launch(
            self.moe_expand,
            (cdiv(n_max, 256), n_rows as u32, 1),
            256,
            stream,
            [
                head[0],
                head[1],
                head[2],
                head[3],
                head[4],
                Arg::P(topk_ids),
                Arg::I(topk as i32),
                Arg::P(tmp_f32),
                Arg::P(y),
                Arg::I(out.code()),
            ],
        )
    }

    /// `W[off + n, k] = bf16(W + scale * sum_j B[n, j] A[j, k])` (BF16 weights, row stride `ldw`).
    pub fn merge_bf16(
        &self,
        stream: &CudaStream,
        w: u64,
        ldw: usize,
        a: u64,
        b: u64,
        rank: usize,
        out_rows: usize,
        k: usize,
        row_offset: usize,
        scale: f32,
    ) -> Result<(), CudaError> {
        if rank == 0 || rank > LORA_MAX_RANK {
            return Err(bad(format!("LoRA merge rank {rank} out of range")));
        }
        self.launch(
            self.merge_bf16,
            (out_rows as u32, cdiv(k, 256), 1),
            256,
            stream,
            [
                Arg::P(w),
                Arg::L(ldw as i64),
                Arg::P(a),
                Arg::P(b),
                Arg::I(rank as i32),
                Arg::I(pad_rank(rank) as i32),
                Arg::I(k as i32),
                Arg::I(row_offset as i32),
                Arg::F(scale),
            ],
        )
    }

    /// Rowwise-E4M3 merge: dequantize each touched row, add the delta, requantize
    /// (`scale = amax / 448`, zero rows 1.0).
    pub fn merge_fp8_rowwise(
        &self,
        stream: &CudaStream,
        w: u64,
        ldw: usize,
        wscale: u64,
        a: u64,
        b: u64,
        rank: usize,
        out_rows: usize,
        k: usize,
        row_offset: usize,
        scale: f32,
    ) -> Result<(), CudaError> {
        if rank == 0 || rank > LORA_MAX_RANK || k > LORA_MERGE_FP8_MAX_K {
            return Err(bad(format!(
                "LoRA FP8 merge rank {rank} / K {k} out of range"
            )));
        }
        self.launch(
            self.merge_fp8,
            (out_rows as u32, 1, 1),
            256,
            stream,
            [
                Arg::P(w),
                Arg::L(ldw as i64),
                Arg::P(wscale),
                Arg::P(a),
                Arg::P(b),
                Arg::I(rank as i32),
                Arg::I(pad_rank(rank) as i32),
                Arg::I(k as i32),
                Arg::I(row_offset as i32),
                Arg::F(scale),
            ],
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{copy_from_device_sync, CudaContext, CudaGraphExec, DeviceBuffer};

    struct Rng(u64);
    impl Rng {
        fn f(&mut self) -> f32 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            ((self.0 >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
        }
    }

    fn f2bf(v: f32) -> u16 {
        let b = v.to_bits();
        ((b + 0x7FFF + ((b >> 16) & 1)) >> 16) as u16
    }
    fn bf2f(v: u16) -> f32 {
        f32::from_bits((v as u32) << 16)
    }
    fn up(stream: &CudaStream, bytes: &[u8]) -> Result<DeviceBuffer, CudaError> {
        let mut buffer = DeviceBuffer::alloc(bytes.len().max(16))?;
        // A pageable upload on the legacy stream can still be pending after the API
        // returns. Order it on the kernel stream and keep the source alive until it finishes.
        buffer.copy_from_host(bytes, stream).unwrap();
        stream.synchronize().unwrap();
        Ok(buffer)
    }

    fn finish_allocation_sensitive_test(result: Result<(), CudaError>) {
        const CUDA_ERROR_OUT_OF_MEMORY: i32 = 2;
        match result {
            Ok(()) => {}
            Err(error) if error.code == CUDA_ERROR_OUT_OF_MEMORY => eprintln!("skipping: {error}"),
            Err(error) => panic!("{error}"),
        }
    }
    fn bf_bytes(v: &[u16]) -> Vec<u8> {
        v.iter().flat_map(|x| x.to_le_bytes()).collect()
    }
    fn dl(ptr: u64, n: usize) -> Vec<u8> {
        let mut v = vec![0u8; n];
        copy_from_device_sync(&mut v, ptr).unwrap();
        v
    }
    fn cosine(a: &[f64], b: &[f64]) -> f64 {
        let (mut d, mut na, mut nb) = (0.0, 0.0, 0.0);
        for (x, y) in a.iter().zip(b) {
            d += x * y;
            na += x * x;
            nb += y * y;
        }
        d / (na.sqrt() * nb.sqrt()).max(1e-30)
    }

    fn gpu() -> Option<CudaContext> {
        let dev = crate::test_device()?;
        let ctx = CudaContext::primary(&dev).expect("failed to retain primary context");
        ctx.set_current().expect("failed to set current context");
        Some(ctx)
    }

    /// One synthetic adapter on the device.
    struct Adapter {
        a: Vec<u16>,
        b: Vec<u16>,
        bias: Option<Vec<u16>>,
        rank: usize,
        k: usize,
        n: usize,
        scale: f32,
        _bufs: Vec<DeviceBuffer>,
        slot: GpuLoraLinearSlot,
    }

    #[allow(clippy::too_many_arguments)]
    fn adapter(
        stream: &CudaStream,
        rng: &mut Rng,
        rank: usize,
        k: usize,
        n: usize,
        off: usize,
        ld: usize,
        scale: f32,
        bias: bool,
    ) -> Result<Adapter, CudaError> {
        let rp = pad_rank(rank);
        let mut a = vec![0u16; rp * k];
        for j in 0..rank {
            for kk in 0..k {
                a[j * k + kk] = f2bf(rng.f() * 0.1);
            }
        }
        let mut b = vec![0u16; n * rp];
        for nn in 0..n {
            for j in 0..rank {
                b[nn * rp + j] = f2bf(rng.f() * 0.1);
            }
        }
        let bias_v = bias.then(|| (0..n).map(|_| f2bf(rng.f() * 0.05)).collect::<Vec<_>>());
        let (da, db) = (up(stream, &bf_bytes(&a))?, up(stream, &bf_bytes(&b))?);
        let dbias = bias_v.as_ref().map(|v| up(stream, &bf_bytes(v))).transpose()?;
        let slot = GpuLoraLinearSlot {
            a_ptr: da.as_device_ptr(),
            b_ptr: db.as_device_ptr(),
            bias_ptr: dbias.as_ref().map_or(0, |d| d.as_device_ptr()),
            rank: rank as i32,
            in_features: k as i32,
            row_offset: off as i32,
            out_rows: n as i32,
            ld_out: ld as i32,
            scale,
        };
        let mut bufs = vec![da, db];
        bufs.extend(dbias);
        Ok(Adapter {
            a,
            b,
            bias: bias_v,
            rank,
            k,
            n,
            scale,
            _bufs: bufs,
            slot,
        })
    }

    impl Adapter {
        /// fp64 CPU reference delta for row `x`.
        fn delta(&self, x: &[u16]) -> Vec<f64> {
            let rp = pad_rank(self.rank);
            let t: Vec<f64> = (0..self.rank)
                .map(|j| {
                    (0..self.k)
                        .map(|kk| bf2f(self.a[j * self.k + kk]) as f64 * bf2f(x[kk]) as f64)
                        .sum()
                })
                .collect();
            (0..self.n)
                .map(|nn| {
                    let s: f64 = (0..self.rank)
                        .map(|j| t[j] * bf2f(self.b[nn * rp + j]) as f64)
                        .sum();
                    let bias = self.bias.as_ref().map_or(0.0, |b| bf2f(b[nn]) as f64);
                    self.scale as f64 * (s + bias)
                })
                .collect()
        }
    }

    struct Fixture {
        k: LoraKernels,
        s: CudaStream,
        slot: DeviceBuffer,
        _tf: DeviceBuffer,
        _tb: DeviceBuffer,
        sc: LoraScratch,
    }

    fn fixture(max_rows: usize) -> Result<Fixture, CudaError> {
        let k = LoraKernels::load().unwrap();
        let s = CudaStream::new_non_blocking().unwrap();
        let slot = DeviceBuffer::alloc(48)?;
        let tf = DeviceBuffer::alloc(LoraScratch::f32_bytes())?;
        let tb = DeviceBuffer::alloc(LoraScratch::bf16_bytes(max_rows))?;
        let sc = LoraScratch {
            tmp_f32: tf.as_device_ptr(),
            tmp_bf16: tb.as_device_ptr(),
            max_rows,
        };
        Ok(Fixture {
            k,
            s,
            slot,
            _tf: tf,
            _tb: tb,
            sc,
        })
    }

    impl Fixture {
        fn set(&mut self, slot: &GpuLoraLinearSlot) {
            self.slot
                .copy_from_host(slots_as_bytes(std::slice::from_ref(slot)), &self.s)
                .unwrap();
        }
        /// Runs the hook on fresh copies of `y0` and returns the output bytes.
        fn run(
            &self,
            x: u64,
            ldx: usize,
            y0: &[u8],
            m: usize,
            r_max: usize,
            n_max: usize,
            out: LoraOut,
        ) -> Vec<u8> {
            let y = up(&self.s, y0).unwrap();
            self.k
                .apply(
                    &self.s,
                    self.slot.as_device_ptr(),
                    x,
                    ldx,
                    y.as_device_ptr(),
                    m,
                    r_max,
                    n_max,
                    out,
                    &self.sc,
                )
                .unwrap();
            self.s.synchronize().unwrap();
            dl(y.as_device_ptr(), y0.len())
        }
    }

    #[test]
    fn lora_decode_row_independent_and_parity() {
        let Some(_ctx) = gpu() else { return };
        let mut f = fixture(8).unwrap();
        let mut rng = Rng(0x1234_5678_9abc);
        // (rank, K, N, row_offset, ld, rslora-style scale, bias)
        let cases = [
            (8usize, 2048usize, 512usize, 0usize, 512usize, 2.0f32, false),
            (32, 4096, 2048, 2048, 8192, 16.0 / 32f32.sqrt(), true),
            (5, 300, 77, 13, 100, 0.7, false),
            (128, 2304, 1024, 0, 1024, 0.25, true),
        ];
        for (ci, &(rank, k, n, off, ld, scale, bias)) in cases.iter().enumerate() {
            let ad = adapter(&f.s, &mut rng, rank, k, n, off, ld, scale, bias).unwrap();
            f.set(&ad.slot);
            let xs: Vec<u16> = (0..8 * k).map(|_| f2bf(rng.f())).collect();
            let x = up(&f.s, &bf_bytes(&xs)).unwrap();
            for out in [LoraOut::Bf16Add, LoraOut::F32Add, LoraOut::Bf16Write] {
                let esz = if out == LoraOut::F32Add { 4 } else { 2 };
                let y0: Vec<u8> = (0..8 * ld)
                    .flat_map(|_| {
                        let v = rng.f();
                        if esz == 4 {
                            v.to_le_bytes().to_vec()
                        } else {
                            f2bf(v).to_le_bytes().to_vec()
                        }
                    })
                    .collect();
                let y8 = f.run(x.as_device_ptr(), k, &y0, 8, rank, n, out);
                for r in 0..8 {
                    let xr = x.as_device_ptr() + (r * k * 2) as u64;
                    let y1 = f.run(
                        xr,
                        k,
                        &y0[r * ld * esz..(r + 1) * ld * esz],
                        1,
                        rank,
                        n,
                        out,
                    );
                    assert_eq!(
                        y1,
                        y8[r * ld * esz..(r + 1) * ld * esz],
                        "case {ci} {out:?}: M=1 != row {r} of M=8"
                    );
                    let d = ad.delta(&xs[r * k..(r + 1) * k]);
                    let got: Vec<f64> = (0..n)
                        .map(|nn| {
                            let i = (r * ld + off + nn) * esz;
                            let (new, old) = if esz == 4 {
                                (
                                    f32::from_le_bytes(y8[i..i + 4].try_into().unwrap()) as f64,
                                    f32::from_le_bytes(y0[i..i + 4].try_into().unwrap()) as f64,
                                )
                            } else {
                                (
                                    bf2f(u16::from_le_bytes([y8[i], y8[i + 1]])) as f64,
                                    bf2f(u16::from_le_bytes([y0[i], y0[i + 1]])) as f64,
                                )
                            };
                            if out == LoraOut::Bf16Write {
                                new
                            } else {
                                new - old
                            }
                        })
                        .collect();
                    let cos = cosine(&got, &d);
                    let tol = if esz == 4 { 0.999999 } else { 0.999 };
                    assert!(cos >= tol, "case {ci} {out:?} row {r}: cos {cos}");
                }
                // untouched columns outside [off, off + n)
                for r in 0..8 {
                    for c in (0..ld).filter(|c| *c < off || *c >= off + n) {
                        let i = (r * ld + c) * esz;
                        assert_eq!(
                            y8[i..i + esz],
                            y0[i..i + esz],
                            "case {ci}: column {c} touched"
                        );
                    }
                }
            }
            println!("lora decode case {ci} (r {rank}, K {k}, N {n}, off {off}): M=1 == M=8 rows (0 ULP), parity ok");
        }
    }

    #[test]
    fn lora_prefill_mma_parity() {
        let Some(_ctx) = gpu() else { return };
        let mut f = fixture(513).unwrap();
        let mut rng = Rng(0xfeed_beef);
        for &(m, rank, k, n, off, ld) in &[
            (64usize, 16usize, 2048usize, 512usize, 0usize, 512usize),
            (513, 32, 2304, 3072, 0, 3072),
            (100, 7, 333, 70, 5, 90),
        ] {
            let ad = adapter(&f.s, &mut rng, rank, k, n, off, ld, 0.5, true).unwrap();
            f.set(&ad.slot);
            let xs: Vec<u16> = (0..m * k).map(|_| f2bf(rng.f())).collect();
            let x = up(&f.s, &bf_bytes(&xs)).unwrap();
            let y0: Vec<u8> = (0..m * ld).flat_map(|_| rng.f().to_le_bytes()).collect();
            let y = f.run(x.as_device_ptr(), k, &y0, m, rank, n, LoraOut::F32Add);
            let mut got = Vec::new();
            let mut want = Vec::new();
            for r in 0..m {
                let d = ad.delta(&xs[r * k..(r + 1) * k]);
                for (nn, &dn) in d.iter().enumerate().take(n) {
                    let i = (r * ld + off + nn) * 4;
                    let new = f32::from_le_bytes(y[i..i + 4].try_into().unwrap()) as f64;
                    let old = f32::from_le_bytes(y0[i..i + 4].try_into().unwrap()) as f64;
                    got.push(new - old);
                    want.push(dn);
                }
            }
            let cos = cosine(&got, &want);
            println!("lora prefill MMA M={m} r={rank} K={k} N={n}: cos {cos:.8}");
            assert!(cos >= 0.99999, "prefill cos {cos}");
        }
    }

    #[test]
    fn lora_graph_slot_swap_bitexact() {
        let Some(_ctx) = gpu() else { return };
        let mut f = fixture(64).unwrap();
        let mut rng = Rng(0xabcdef);
        let (k, n) = (2048usize, 1024usize);
        let a1 = adapter(&f.s, &mut rng, 16, k, n, 0, n, 1.0, false).unwrap();
        let a2 = adapter(&f.s, &mut rng, 32, k, n, 0, n, 0.5, true).unwrap();
        let base = GpuLoraLinearSlot::inactive(k, 0, n, n);
        for m in [1usize, 8, 37] {
            let xs: Vec<u16> = (0..m * k).map(|_| f2bf(rng.f())).collect();
            let x = up(&f.s, &bf_bytes(&xs)).unwrap();
            let y0 = bf_bytes(&(0..m * n).map(|_| f2bf(rng.f())).collect::<Vec<_>>());
            let mut y = up(&f.s, &y0).unwrap();
            let yp = y.as_device_ptr();
            let graph = CudaGraphExec::capture(&f.s, || {
                f.k.apply(
                    &f.s,
                    f.slot.as_device_ptr(),
                    x.as_device_ptr(),
                    k,
                    yp,
                    m,
                    32,
                    n,
                    LoraOut::Bf16Add,
                    &f.sc,
                )
            })
            .unwrap();
            for (name, slot) in [
                ("a1", &a1.slot),
                ("base", &base),
                ("a2", &a2.slot),
                ("a1", &a1.slot),
            ] {
                f.set(slot);
                let eager = f.run(x.as_device_ptr(), k, &y0, m, 32, n, LoraOut::Bf16Add);
                y.copy_from_host(&y0, &f.s).unwrap();
                graph.launch(&f.s).unwrap();
                f.s.synchronize().unwrap();
                let got = dl(yp, y0.len());
                assert_eq!(got, eager, "M={m} {name}: graph != eager");
                if name == "base" {
                    assert_eq!(got, y0, "M={m}: rank 0 touched y");
                } else {
                    assert_ne!(got, y0, "M={m} {name}: adapter had no effect");
                }
            }
            println!("lora graph M={m}: a1 -> base -> a2 -> a1 slot swaps == eager (0 ULP), base untouched");
        }
    }

    /// Device time of one LoRA side branch (shrink + expand) per shape, measured over a
    /// CUDA graph of 100 back-to-back hooks (no launch gaps).
    #[test]
    fn lora_kernel_timings() {
        let Some(_ctx) = gpu() else { return };
        finish_allocation_sensitive_test(run_lora_kernel_timings());
    }

    fn run_lora_kernel_timings() -> Result<(), CudaError> {
        let mut f = fixture(512)?;
        let mut rng = Rng(4242);
        for (k, n, rank) in [
            (2048usize, 8192usize, 16usize),
            (2304, 3072, 16),
            (2304, 3072, 64),
        ] {
            let ad = adapter(&f.s, &mut rng, rank, k, n, 0, n, 1.0, false)?;
            f.set(&ad.slot);
            let mut line = format!("lora K={k} N={n} r={rank}:");
            for m in [1usize, 8, 512] {
                let xs: Vec<u16> = (0..m * k).map(|_| f2bf(rng.f())).collect();
                let x = up(&f.s, &bf_bytes(&xs))?;
                let y = up(&f.s, &vec![0u8; m * n * 2])?;
                let graph = CudaGraphExec::capture(&f.s, || {
                    for _ in 0..100 {
                        f.k.apply(
                            &f.s,
                            f.slot.as_device_ptr(),
                            x.as_device_ptr(),
                            k,
                            y.as_device_ptr(),
                            m,
                            rank,
                            n,
                            LoraOut::Bf16Add,
                            &f.sc,
                        )?;
                    }
                    Ok(())
                })
                .unwrap();
                graph.launch(&f.s).unwrap();
                let (t0, t1) = (
                    crate::CudaEvent::new().unwrap(),
                    crate::CudaEvent::new().unwrap(),
                );
                t0.record(&f.s).unwrap();
                for _ in 0..5 {
                    graph.launch(&f.s).unwrap();
                }
                t1.record(&f.s).unwrap();
                t1.synchronize().unwrap();
                let us = t1.elapsed_ms(&t0).unwrap() as f64 * 1000.0 / 500.0;
                line.push_str(&format!(" M={m} {us:.2} us"));
            }
            println!("{line}");
        }
        Ok(())
    }

    #[test]
    fn lora_merge_matches_reference() {
        let Some(_ctx) = gpu() else { return };
        let f = fixture(8).unwrap();
        let mut rng = Rng(77);
        let (k, n_total, n, off, rank) = (512usize, 96usize, 64usize, 16usize, 8usize);
        let ad = adapter(&f.s, &mut rng, rank, k, n, off, n_total, 0.75, false).unwrap();
        let w: Vec<u16> = (0..n_total * k).map(|_| f2bf(rng.f() * 0.2)).collect();
        let dw = up(&f.s, &bf_bytes(&w)).unwrap();
        f.k.merge_bf16(
            &f.s,
            dw.as_device_ptr(),
            k,
            ad.slot.a_ptr,
            ad.slot.b_ptr,
            rank,
            n,
            k,
            off,
            0.75,
        )
        .unwrap();
        f.s.synchronize().unwrap();
        let got = dl(dw.as_device_ptr(), w.len() * 2);
        let rp = pad_rank(rank);
        let mut max_err = 0f64;
        for row in 0..n_total {
            for kk in 0..k {
                let g = bf2f(u16::from_le_bytes([
                    got[(row * k + kk) * 2],
                    got[(row * k + kk) * 2 + 1],
                ])) as f64;
                let mut want = bf2f(w[row * k + kk]) as f64;
                if (off..off + n).contains(&row) {
                    let nn = row - off;
                    let d: f64 = (0..rank)
                        .map(|j| bf2f(ad.b[nn * rp + j]) as f64 * bf2f(ad.a[j * k + kk]) as f64)
                        .sum();
                    want += 0.75 * d;
                } else {
                    assert_eq!(g, want, "untouched row {row} changed");
                }
                max_err = max_err.max((g - want).abs() / want.abs().max(1e-2));
            }
        }
        assert!(max_err < 1e-2, "merge rel err {max_err}");
    }

    #[test]
    fn lora_rows_mixed_adapters_match_solo() {
        let Some(_ctx) = gpu() else { return };
        let mut f = fixture(8).unwrap();
        let mut rng = Rng(0x5eed);
        let (k, n) = (2304usize, 1536usize);
        let a1 = adapter(&f.s, &mut rng, 16, k, n, 0, n, 0.75, true).unwrap();
        let a2 = adapter(&f.s, &mut rng, 40, k, n, 0, n, 1.5, false).unwrap();
        let base = GpuLoraLinearSlot::inactive(k, 0, n, n);
        // table rows: 0 = base, 1 = a1, 2 = a2 (one hook)
        let table = up(&f.s, slots_as_bytes(&[base, a1.slot, a2.slot])).unwrap();
        let rows: Vec<u32> = vec![1, 0, 2, 1, 2, 0, 0, 1];
        for m in [4usize, 8] {
            let d_rows = up(&f.s, &rows[..m]
                .iter()
                .flat_map(|r| r.to_le_bytes())
                .collect::<Vec<_>>())
            .unwrap();
            let sel = RowAdapters {
                rows: d_rows.as_device_ptr(),
                all_slots: table.as_device_ptr(),
                stride: 1,
                hook: 0,
            };
            let xs: Vec<u16> = (0..m * k).map(|_| f2bf(rng.f())).collect();
            let x = up(&f.s, &bf_bytes(&xs)).unwrap();
            for out in [LoraOut::Bf16Add, LoraOut::Bf16Write] {
                let y0 = bf_bytes(&(0..m * n).map(|_| f2bf(rng.f())).collect::<Vec<_>>());
                let y = up(&f.s, &y0).unwrap();
                f.k.apply_rows(
                    &f.s,
                    &sel,
                    x.as_device_ptr(),
                    k,
                    y.as_device_ptr(),
                    m,
                    40,
                    n,
                    out,
                    &f.sc,
                )
                .unwrap();
                f.s.synchronize().unwrap();
                let got = dl(y.as_device_ptr(), y0.len());
                for (r, &ad) in rows[..m].iter().enumerate() {
                    let slot = [&base, &a1.slot, &a2.slot][ad as usize];
                    f.set(slot);
                    let solo = f.run(
                        x.as_device_ptr() + (r * k * 2) as u64,
                        k,
                        &y0[r * n * 2..(r + 1) * n * 2],
                        1,
                        40,
                        n,
                        out,
                    );
                    assert_eq!(
                        &got[r * n * 2..(r + 1) * n * 2],
                        &solo[..],
                        "M={m} row {r} (adapter {ad}) {out:?}"
                    );
                }
            }
        }
        println!(
            "lora per-row adapters [1, 0, 2, 1, ...] == solo launches (0 ULP), base rows untouched"
        );
    }

    /// Routed-expert adapter: per-expert `A [E, r_pad, K]`, `B [E, N, r_pad]` (or one shared
    /// slice when `shared_*`).
    struct MoeAdapter {
        a: Vec<u16>,
        b: Vec<u16>,
        ea: usize,
        eb: usize,
        rank: usize,
        k: usize,
        n: usize,
        scale: f32,
        _bufs: Vec<DeviceBuffer>,
        slot: GpuLoraMoeSlot,
    }

    #[allow(clippy::too_many_arguments)]
    fn moe_adapter(
        stream: &CudaStream,
        rng: &mut Rng,
        e: usize,
        shared_a: bool,
        shared_b: bool,
        rank: usize,
        k: usize,
        n: usize,
        off: usize,
        ld: usize,
        scale: f32,
    ) -> Result<MoeAdapter, CudaError> {
        let rp = pad_rank(rank);
        let (ea, eb) = (if shared_a { 1 } else { e }, if shared_b { 1 } else { e });
        let mut a = vec![0u16; ea * rp * k];
        for x in 0..ea {
            for j in 0..rank {
                for kk in 0..k {
                    a[(x * rp + j) * k + kk] = f2bf(rng.f() * 0.1);
                }
            }
        }
        let mut b = vec![0u16; eb * n * rp];
        for x in 0..eb {
            for nn in 0..n {
                for j in 0..rank {
                    b[(x * n + nn) * rp + j] = f2bf(rng.f() * 0.1);
                }
            }
        }
        let (da, db) = (up(stream, &bf_bytes(&a))?, up(stream, &bf_bytes(&b))?);
        let slot = GpuLoraMoeSlot {
            a_ptr: da.as_device_ptr(),
            b_ptr: db.as_device_ptr(),
            a_expert_stride: if shared_a { 0 } else { (rp * k) as i64 },
            b_expert_stride: if shared_b { 0 } else { (n * rp) as i64 },
            rank: rank as i32,
            in_features: k as i32,
            row_offset: off as i32,
            out_rows: n as i32,
            ld_out: ld as i32,
            topk: 8,
            scale,
            _pad: 0,
        };
        Ok(MoeAdapter {
            a,
            b,
            ea,
            eb,
            rank,
            k,
            n,
            scale,
            _bufs: vec![da, db],
            slot,
        })
    }

    impl MoeAdapter {
        /// The same adapter with every shared slice replicated to `[E, ...]`.
        fn replicated(&self, stream: &CudaStream, e: usize) -> Result<MoeAdapter, CudaError> {
            let rp = pad_rank(self.rank);
            let a: Vec<u16> = (0..e)
                .flat_map(|x| {
                    let s = if self.ea == 1 { 0 } else { x };
                    self.a[s * rp * self.k..(s + 1) * rp * self.k].to_vec()
                })
                .collect();
            let b: Vec<u16> = (0..e)
                .flat_map(|x| {
                    let s = if self.eb == 1 { 0 } else { x };
                    self.b[s * self.n * rp..(s + 1) * self.n * rp].to_vec()
                })
                .collect();
            let (da, db) = (up(stream, &bf_bytes(&a))?, up(stream, &bf_bytes(&b))?);
            let slot = GpuLoraMoeSlot {
                a_ptr: da.as_device_ptr(),
                b_ptr: db.as_device_ptr(),
                a_expert_stride: (rp * self.k) as i64,
                b_expert_stride: (self.n * rp) as i64,
                ..self.slot
            };
            Ok(MoeAdapter {
                a,
                b,
                ea: e,
                eb: e,
                _bufs: vec![da, db],
                slot,
                ..*self
            })
        }

        /// fp64 delta of expert `e` for input row `x`.
        fn delta(&self, e: usize, x: &[u16]) -> Vec<f64> {
            let rp = pad_rank(self.rank);
            let (sa, sb) = (
                if self.ea == 1 { 0 } else { e },
                if self.eb == 1 { 0 } else { e },
            );
            let t: Vec<f64> = (0..self.rank)
                .map(|j| {
                    (0..self.k)
                        .map(|kk| {
                            bf2f(self.a[(sa * rp + j) * self.k + kk]) as f64 * bf2f(x[kk]) as f64
                        })
                        .sum()
                })
                .collect();
            (0..self.n)
                .map(|nn| {
                    self.scale as f64
                        * (0..self.rank)
                            .map(|j| t[j] * bf2f(self.b[(sb * self.n + nn) * rp + j]) as f64)
                            .sum::<f64>()
                })
                .collect()
        }
    }

    #[test]
    fn lora_moe_grouped_parity() {
        let Some(_ctx) = gpu() else { return };
        finish_allocation_sensitive_test(run_lora_moe_grouped_parity());
    }

    fn run_lora_moe_grouped_parity() -> Result<(), CudaError> {
        let f = fixture(8)?;
        let mut rng = Rng(0xe7e7);
        let (e, topk, h, inter) = (64usize, 8usize, 1024usize, 256usize);
        let tmp = DeviceBuffer::alloc(64 * 8 * LORA_MAX_RANK * 4)?;
        // gate (off 0) / up (off I) into delta_gu [M * 8, 2 I]; down over per-slot rows into y [M, H]
        let gate = moe_adapter(&f.s, &mut rng, e, true, false, 16, h, inter, 0, 2 * inter, 0.5)?;
        let up_ = moe_adapter(
            &f.s,
            &mut rng,
            e,
            false,
            true,
            16,
            h,
            inter,
            inter,
            2 * inter,
            0.5,
        )?;
        let down = moe_adapter(&f.s, &mut rng, e, false, false, 24, inter, h, 0, h, 1.25)?;
        let m_max = 8usize;
        let ids: Vec<i32> = (0..m_max * topk)
            .map(|i| ((i * 37 + i / 8 * 11) % e) as i32)
            .collect();
        let d_ids = up(&f.s, &ids.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>())?;
        let xs: Vec<u16> = (0..m_max * h).map(|_| f2bf(rng.f())).collect();
        let acts: Vec<u16> = (0..m_max * topk * inter).map(|_| f2bf(rng.f())).collect();
        let (x, act) = (up(&f.s, &bf_bytes(&xs))?, up(&f.s, &bf_bytes(&acts))?);
        let y0: Vec<u16> = (0..m_max * h).map(|_| f2bf(rng.f())).collect();
        let slot_buf = |ad: &MoeAdapter| up(&f.s, moe_slots_as_bytes(std::slice::from_ref(&ad.slot)));
        let run = |m: usize,
                   g: &MoeAdapter,
                   u: &MoeAdapter,
                   d: &MoeAdapter,
                   sel: Option<&RowAdapters>,
                   hooks: [usize; 3]|
         -> Result<_, CudaError> {
            let dgu = DeviceBuffer::alloc(m * topk * 2 * inter * 2)?;
            let y = up(&f.s, &bf_bytes(&y0[..m * h]))?;
            let (sg, su, sd) = (slot_buf(g)?, slot_buf(u)?, slot_buf(d)?);
            for (ad, slot, hook) in [(g, &sg, hooks[0]), (u, &su, hooks[1])] {
                let sel = sel.map(|s| RowAdapters { hook, ..*s });
                f.k.moe_apply(
                    &f.s,
                    slot.as_device_ptr(),
                    sel.as_ref(),
                    x.as_device_ptr(),
                    h,
                    false,
                    d_ids.as_device_ptr(),
                    topk,
                    m,
                    dgu.as_device_ptr(),
                    ad.rank.max(32),
                    inter,
                    MoeOut::PairWrite,
                    tmp.as_device_ptr(),
                )
                .unwrap();
            }
            let sel = sel.map(|s| RowAdapters {
                hook: hooks[2],
                ..*s
            });
            f.k.moe_apply(
                &f.s,
                sd.as_device_ptr(),
                sel.as_ref(),
                act.as_device_ptr(),
                inter,
                true,
                d_ids.as_device_ptr(),
                topk,
                m,
                y.as_device_ptr(),
                d.rank.max(32),
                h,
                MoeOut::TopkSumAdd,
                tmp.as_device_ptr(),
            )
            .unwrap();
            f.s.synchronize().unwrap();
            Ok((
                dl(dgu.as_device_ptr(), m * topk * 2 * inter * 2),
                dl(y.as_device_ptr(), m * h * 2),
            ))
        };
        let (g8, y8) = run(8, &gate, &up_, &down, None, [0, 0, 0])?;
        let (g1, y1) = run(1, &gate, &up_, &down, None, [0, 0, 0])?;
        assert_eq!(&g8[..g1.len()], &g1[..], "w13 delta: M=1 != row 0 of M=8");
        assert_eq!(&y8[..y1.len()], &y1[..], "w2 delta: M=1 != row 0 of M=8");
        // stride-0 broadcast == replicated slices
        let (gr, ur) = (gate.replicated(&f.s, e)?, up_.replicated(&f.s, e)?);
        let (g8r, y8r) = run(8, &gr, &ur, &down, None, [0, 0, 0])?;
        assert_eq!(
            g8, g8r,
            "shared-A / shared-B broadcast != replicated [E, ...]"
        );
        assert_eq!(y8, y8r);
        // fp64 reference
        let u16s = |v: &[u8]| {
            v.as_chunks::<2>()
                .0
                .iter()
                .map(|&c| u16::from_le_bytes(c))
                .collect::<Vec<u16>>()
        };
        let (gv, yv) = (u16s(&g8), u16s(&y8));
        let (mut got, mut want) = (Vec::new(), Vec::new());
        for p in 0..m_max * topk {
            let (tok, ex) = (p / topk, ids[p] as usize);
            let xr = &xs[tok * h..(tok + 1) * h];
            for (ad, off) in [(&gate, 0), (&up_, inter)] {
                for (nn, d) in ad.delta(ex, xr).into_iter().enumerate() {
                    got.push(bf2f(gv[p * 2 * inter + off + nn]) as f64);
                    want.push(d);
                }
            }
        }
        let c13 = cosine(&got, &want);
        let (mut got, mut want) = (Vec::new(), Vec::new());
        for t in 0..m_max {
            let mut acc = vec![0f64; h];
            for k in 0..topk {
                let p = t * topk + k;
                for (nn, d) in down
                    .delta(ids[p] as usize, &acts[p * inter..(p + 1) * inter])
                    .into_iter()
                    .enumerate()
                {
                    acc[nn] += d;
                }
            }
            for nn in 0..h {
                got.push(bf2f(yv[t * h + nn]) as f64 - bf2f(y0[t * h + nn]) as f64);
                want.push(acc[nn]);
            }
        }
        let c2 = cosine(&got, &want);
        println!("lora MoE w13 delta cos {c13:.8}, w2 top-k sum cos {c2:.8} (fp64 reference)");
        assert!(c13 >= 0.9999 && c2 >= 0.9999, "{c13} {c2}");
        // per-row adapters: rows [1, 0, 2, 1] -> table rows 0 = base, 1 = this, 2 = other
        let gate2 = moe_adapter(&f.s, &mut rng, e, false, false, 8, h, inter, 0, 2 * inter, 2.0)?;
        let up2 = moe_adapter(
            &f.s,
            &mut rng,
            e,
            false,
            false,
            8,
            h,
            inter,
            inter,
            2 * inter,
            2.0,
        )?;
        let down2 = moe_adapter(&f.s, &mut rng, e, true, true, 32, inter, h, 0, h, 0.5)?;
        let inact = |ad: &MoeAdapter| GpuLoraMoeSlot {
            a_ptr: 0,
            b_ptr: 0,
            rank: 0,
            ..ad.slot
        };
        // 3 hooks per table row: [gate, up, down]
        let table: Vec<GpuLoraMoeSlot> = vec![
            inact(&gate),
            inact(&up_),
            inact(&down),
            gate.slot,
            up_.slot,
            down.slot,
            gate2.slot,
            up2.slot,
            down2.slot,
        ];
        let d_table = up(&f.s, moe_slots_as_bytes(&table))?;
        let rows = [1u32, 0, 2, 1];
        let d_rows = up(&f.s, &rows
            .iter()
            .flat_map(|r| r.to_le_bytes())
            .collect::<Vec<_>>())?;
        let sel = RowAdapters {
            rows: d_rows.as_device_ptr(),
            all_slots: d_table.as_device_ptr(),
            stride: 3,
            hook: 0,
        };
        let (gm, ym) = run(4, &gate, &up_, &down, Some(&sel), [0, 1, 2])?;
        let base_g = moe_adapter(&f.s, &mut rng, e, false, false, 8, h, inter, 0, 2 * inter, 0.0)?;
        let mut base_ad = |o: &MoeAdapter| -> Result<_, CudaError> {
            Ok(MoeAdapter {
                slot: inact(o),
                ..moe_adapter(&f.s, &mut rng, 1, true, true, 1, o.k, o.n, 0, 1, 0.0)?
            })
        };
        let (bg, bu, bd) = (base_ad(&gate)?, base_ad(&up_)?, base_ad(&down)?);
        let _ = base_g;
        let row_g = 2 * inter * topk * 2;
        for (r, &ad) in rows.iter().enumerate() {
            let solo: [&MoeAdapter; 3] = match ad {
                0 => [&bg, &bu, &bd],
                1 => [&gate, &up_, &down],
                _ => [&gate2, &up2, &down2],
            };
            // solo launch of token r alone: shift ids / inputs to row 0
            let ids_r = up(&f.s, &ids[r * topk..(r + 1) * topk]
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect::<Vec<_>>())?;
            let x_r = up(&f.s, &bf_bytes(&xs[r * h..(r + 1) * h]))?;
            let a_r = up(&f.s, &bf_bytes(&acts[r * topk * inter..(r + 1) * topk * inter]))?;
            let dgu = DeviceBuffer::alloc(row_g)?;
            let y = up(&f.s, &bf_bytes(&y0[r * h..(r + 1) * h]))?;
            for (i, adp) in solo[..2].iter().enumerate() {
                let sb = slot_buf(adp)?;
                let _ = i;
                f.k.moe_apply(
                    &f.s,
                    sb.as_device_ptr(),
                    None,
                    x_r.as_device_ptr(),
                    h,
                    false,
                    ids_r.as_device_ptr(),
                    topk,
                    1,
                    dgu.as_device_ptr(),
                    32,
                    inter,
                    MoeOut::PairWrite,
                    tmp.as_device_ptr(),
                )
                .unwrap();
                f.s.synchronize().unwrap();
            }
            let sb = slot_buf(solo[2])?;
            f.k.moe_apply(
                &f.s,
                sb.as_device_ptr(),
                None,
                a_r.as_device_ptr(),
                inter,
                true,
                ids_r.as_device_ptr(),
                topk,
                1,
                y.as_device_ptr(),
                32,
                h,
                MoeOut::TopkSumAdd,
                tmp.as_device_ptr(),
            )
            .unwrap();
            f.s.synchronize().unwrap();
            assert_eq!(
                &gm[r * row_g..(r + 1) * row_g],
                &dl(dgu.as_device_ptr(), row_g)[..],
                "row {r} (adapter {ad}) w13"
            );
            assert_eq!(
                &ym[r * h * 2..(r + 1) * h * 2],
                &dl(y.as_device_ptr(), h * 2)[..],
                "row {r} (adapter {ad}) w2"
            );
        }
        println!("lora MoE: M=1 == row 0 of M=8, stride-0 broadcast == replicated, per-row [1, 0, 2, 1] == solo (0 ULP)");
        Ok(())
    }
}
