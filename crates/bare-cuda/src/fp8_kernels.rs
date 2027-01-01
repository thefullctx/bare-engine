use std::ffi::{c_int, c_void};

use crate::{CudaError, CudaModule, CudaStream};

pub const FP8_DENSE_CUBIN: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/fp8_dense.cubin"));

pub const FP8_GEMM_MAX_SEGS: usize = 8;

#[repr(C)]
#[derive(Clone, Copy)]
pub struct GemmSegsFp8Desc {
    pub w: [u64; FP8_GEMM_MAX_SEGS],
    pub s: [u64; FP8_GEMM_MAX_SEGS],
    pub o: [u64; FP8_GEMM_MAX_SEGS],
    pub n: [i32; FP8_GEMM_MAX_SEGS],
    pub xsel: [i32; FP8_GEMM_MAX_SEGS],
    pub start: [i32; FP8_GEMM_MAX_SEGS],
    pub count: i32,
}

impl Default for GemmSegsFp8Desc {
    fn default() -> Self {
        Self {
            w: [0; FP8_GEMM_MAX_SEGS],
            s: [0; FP8_GEMM_MAX_SEGS],
            o: [0; FP8_GEMM_MAX_SEGS],
            n: [0; FP8_GEMM_MAX_SEGS],
            xsel: [0; FP8_GEMM_MAX_SEGS],
            start: [0; FP8_GEMM_MAX_SEGS],
            count: 0,
        }
    }
}

impl GemmSegsFp8Desc {
    pub fn add(&mut self, w: u64, scale: u64, out: u64, n: i32, xsel: i32) -> &mut Self {
        let idx = self.count as usize;
        assert!(idx < FP8_GEMM_MAX_SEGS, "too many FP8 GEMM segments");
        let start = if idx == 0 {
            0
        } else {
            let prev = idx - 1;
            self.start[prev] + ((self.n[prev] + 1) & !1)
        };
        self.w[idx] = w;
        self.s[idx] = scale;
        self.o[idx] = out;
        self.n[idx] = n;
        self.xsel[idx] = xsel;
        self.start[idx] = start;
        self.count += 1;
        self
    }

    pub fn total_padded_rows(&self) -> u32 {
        if self.count == 0 {
            return 0;
        }
        let last = (self.count - 1) as usize;
        (self.start[last] + ((self.n[last] + 1) & !1)) as u32
    }
}

/// Arithmetic of a rowwise-FP8 prefill linear (`M > 8`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Fp8GemmMode {
    /// BF16 activations against exactly widened E4M3 weights.
    #[default]
    Exact,
    /// Opt-in FAST: activations are quantized per row to E4M3 (absmax / 448) into `scratch`
    /// (16-byte aligned, at least [`w8a8_scratch_bytes`]), then multiplied on E4M3 tensor
    /// cores. This lowers activation precision. Launches outside [`w8a8_eligible`] run EXACT.
    FastW8A8 { scratch: u64, scratch_bytes: usize },
}

/// Dynamic shared memory of the W8A8 kernels (`W8_SMEM_BYTES` in `fp8_dense.cu` / `qwen4.cu`).
pub(crate) const W8A8_SMEM: u32 = 4 * 2 * 128 * 64;
/// W8A8 output tile, both dimensions (`W8_BM`, `W8_BN`).
pub(crate) const W8A8_TILE: u32 = 128;

/// Bytes of row scales ahead of the quantized codes, padded so the codes stay aligned.
pub(crate) fn w8a8_scale_bytes(m: usize) -> usize {
    (m * 4).next_multiple_of(128)
}

/// Scratch a W8A8 launch needs for `m` activation rows of width `k`.
pub fn w8a8_scratch_bytes(m: usize, k: usize) -> usize {
    w8a8_scale_bytes(m) + m * k
}

/// Whether the W8A8 kernels take this launch: prefill rows, rowwise FP8 weights (a row-scale
/// pointer), K in whole 64-wide tiles, 16-byte aligned activation rows and weights.
pub fn w8a8_eligible(m: usize, k: usize, x: u64, ldx: usize, w: u64, row_scales: u64) -> bool {
    m > 8
        && k > 0
        && k.is_multiple_of(64)
        && ldx.is_multiple_of(8)
        && row_scales != 0
        && (x | w).is_multiple_of(16)
}

pub struct Fp8DenseKernels {
    quantize_activations_bf16: *mut c_void,
    quantize_activations_f32: *mut c_void,
    fp8_gemm_w8a8_mma_bf16: *mut c_void,
    fp8_gemm_w8a8_mma_f32: *mut c_void,
    _module: CudaModule,
    quantize_bf16_to_fp8_rowwise: *mut c_void,
    linear_fp8_batched_bf16: *mut c_void,
    linear_fp8_batched_f32: *mut c_void,
    fp8_gemm_mma_bf16: *mut c_void,
    fp8_gemm_mma_f32: *mut c_void,
    linear_seg_fp8: [*mut c_void; 8],
}

/// Rows of the skinny kernels' per-pass token tile and output rows per CTA (8 warps).
const GEMV_ROWS: u32 = 8;
/// Output rows owned by one warp of `linear_seg_fp8_m*` (must match `FP8_SEG_R`).
const SEG_ROWS_PER_WARP: u32 = 2;
/// Tensor-core prefill tile (`FG2_BM` x `FG2_BN` in `fp8_dense.cu`) and its dynamic shared
/// memory: 4 stages x (128 x 32 BF16 + 128 x 32 E4M3) + 2 x 128 x 32 BF16 = 64 KiB.
const MMA_BM: u32 = 128;
const MMA_BN: u32 = 128;
const MMA_SMEM: u32 = 4 * (128 * 32 * 2 + 128 * 32) + 2 * 128 * 32 * 2;
const CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES: c_int = 8;

extern "C" {
    fn cuFuncSetAttribute(hfunc: *mut c_void, attrib: c_int, value: c_int) -> c_int;
}

/// `M > 8` prefill takes the BF16 tensor-core GEMM when K tiles evenly by 32 and the
/// operands are 16-byte aligned; everything else stays on the row-independent GEMV.
fn use_mma(m_tokens: i32, k: i32, x: u64, w: u64) -> bool {
    m_tokens > 8 && k >= 32 && k % 32 == 0 && (x | w).is_multiple_of(16)
}

// SAFETY: `Fp8DenseKernels` holds its `CudaModule`(s) (`Send + Sync`) plus `CUfunction`
// handles looked up from it at construction; they are never mutated afterwards and
// remain valid until the owned module(s) unload on drop. Launching a function handle
// from several threads is thread-safe in the driver; launches carry their own
// parameters and stream.
unsafe impl Send for Fp8DenseKernels {}
unsafe impl Sync for Fp8DenseKernels {}

fn launch_raw(
    func: *mut c_void,
    grid: (u32, u32, u32),
    block: (u32, u32, u32),
    stream: &CudaStream,
    params: &mut [*mut c_void],
) -> Result<(), CudaError> {
    launch_raw_smem(func, grid, block, 0, stream, params)
}

fn launch_raw_smem(
    func: *mut c_void,
    grid: (u32, u32, u32),
    block: (u32, u32, u32),
    smem_bytes: u32,
    stream: &CudaStream,
    params: &mut [*mut c_void],
) -> Result<(), CudaError> {
    let code = unsafe {
        crate::ffi::cuLaunchKernel(
            func,
            grid.0,
            grid.1,
            grid.2,
            block.0,
            block.1,
            block.2,
            smem_bytes,
            stream.raw(),
            params.as_mut_ptr(),
            std::ptr::null_mut(),
        )
    };
    if code == crate::ffi::CUDA_SUCCESS {
        Ok(())
    } else {
        Err(CudaError {
            code,
            name: format!("CUresult({code})"),
            message: String::from("fp8_dense kernel launch failed"),
            op: "cuLaunchKernel",
        })
    }
}

impl Fp8DenseKernels {
    pub fn load() -> Result<Self, CudaError> {
        let module = CudaModule::from_cubin(FP8_DENSE_CUBIN)?;
        let get = |name: &str| module.function(name).map(|f| f.raw());
        let get_mma = |name: &str| -> Result<*mut c_void, CudaError> {
            let f = get(name)?;
            let code = unsafe {
                cuFuncSetAttribute(
                    f,
                    CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                    MMA_SMEM as c_int,
                )
            };
            if code == crate::ffi::CUDA_SUCCESS {
                Ok(f)
            } else {
                Err(CudaError {
                    code,
                    name: format!("CUresult({code})"),
                    message: String::from(
                        "cuFuncSetAttribute(MAX_DYNAMIC_SHARED_SIZE_BYTES) failed",
                    ),
                    op: "cuFuncSetAttribute",
                })
            }
        };
        const _: () = assert!(W8A8_SMEM == MMA_SMEM); // `get_mma` opts in to MMA_SMEM
        Ok(Self {
            quantize_activations_bf16: get("fp8_quantize_activations_bf16")?,
            quantize_activations_f32: get("fp8_quantize_activations_f32")?,
            fp8_gemm_w8a8_mma_bf16: get_mma("fp8_gemm_w8a8_mma_bf16")?,
            fp8_gemm_w8a8_mma_f32: get_mma("fp8_gemm_w8a8_mma_f32")?,
            quantize_bf16_to_fp8_rowwise: get("quantize_bf16_to_fp8_rowwise")?,
            linear_fp8_batched_bf16: get("linear_fp8_batched_bf16")?,
            linear_fp8_batched_f32: get("linear_fp8_batched_f32")?,
            fp8_gemm_mma_bf16: get_mma("fp8_gemm_mma_bf16")?,
            fp8_gemm_mma_f32: get_mma("fp8_gemm_mma_f32")?,
            linear_seg_fp8: [
                get("linear_seg_fp8_m1")?,
                get("linear_seg_fp8_m2")?,
                get("linear_seg_fp8_m3")?,
                get("linear_seg_fp8_m4")?,
                get("linear_seg_fp8_m5")?,
                get("linear_seg_fp8_m6")?,
                get("linear_seg_fp8_m7")?,
                get("linear_seg_fp8_m8")?,
            ],
            _module: module,
        })
    }

    pub fn quantize_bf16_to_fp8_rowwise(
        &self,
        stream: &CudaStream,
        mut w_bf16: u64,
        mut n: i32,
        mut k: i32,
        mut w_fp8: u64,
        mut row_scales: u64,
    ) -> Result<(), CudaError> {
        let mut p = [
            &mut w_bf16 as *mut _ as *mut c_void,
            &mut n as *mut _ as *mut c_void,
            &mut k as *mut _ as *mut c_void,
            &mut w_fp8 as *mut _ as *mut c_void,
            &mut row_scales as *mut _ as *mut c_void,
        ];
        launch_raw(
            self.quantize_bf16_to_fp8_rowwise,
            (n as u32, 1, 1),
            (128, 1, 1),
            stream,
            &mut p,
        )
    }

    /// `out[t, n] = bf16(row_scales[n] * x[t, :] . w[n, :])`. `M > 8` with `K % 32 == 0`
    /// (16-byte aligned operands) runs the BF16 tensor-core GEMM; everything else runs the
    /// row-independent 8-warp GEMV (row `t` of any `M` matches `M = 1` bit-for-bit).
    pub fn linear_fp8_batched_bf16(
        &self,
        stream: &CudaStream,
        mut x: u64,
        mut w: u64,
        mut row_scales: u64,
        mut m_tokens: i32,
        mut k: i32,
        mut n: i32,
        mut out: u64,
    ) -> Result<(), CudaError> {
        if m_tokens <= 0 || n <= 0 {
            return Ok(());
        }
        let (func, grid, smem) = if use_mma(m_tokens, k, x, w) {
            let tiles = (m_tokens as u32).div_ceil(MMA_BM) * (n as u32).div_ceil(MMA_BN);
            (self.fp8_gemm_mma_bf16, (tiles, 1), MMA_SMEM)
        } else {
            let grid = (
                (n as u32).div_ceil(GEMV_ROWS),
                (m_tokens as u32).div_ceil(GEMV_ROWS),
            );
            (self.linear_fp8_batched_bf16, grid, 0)
        };
        let mut p = [
            &mut x as *mut _ as *mut c_void,
            &mut w as *mut _ as *mut c_void,
            &mut row_scales as *mut _ as *mut c_void,
            &mut m_tokens as *mut _ as *mut c_void,
            &mut k as *mut _ as *mut c_void,
            &mut n as *mut _ as *mut c_void,
            &mut out as *mut _ as *mut c_void,
        ];
        launch_raw_smem(func, (grid.0, grid.1, 1), (256, 1, 1), smem, stream, &mut p)
    }

    /// As [`Self::linear_fp8_batched_bf16`] but stores the full-precision f32 value
    /// `row_scales[n] * x[t, :] . w[n, :]` (no BF16 rounding).
    pub fn linear_fp8_batched_f32(
        &self,
        stream: &CudaStream,
        mut x: u64,
        mut w: u64,
        mut row_scales: u64,
        mut m_tokens: i32,
        mut k: i32,
        mut n: i32,
        mut out: u64,
    ) -> Result<(), CudaError> {
        if m_tokens <= 0 || n <= 0 {
            return Ok(());
        }
        let (func, grid, smem) = if use_mma(m_tokens, k, x, w) {
            let tiles = (m_tokens as u32).div_ceil(MMA_BM) * (n as u32).div_ceil(MMA_BN);
            (self.fp8_gemm_mma_f32, (tiles, 1), MMA_SMEM)
        } else {
            let grid = (
                (n as u32).div_ceil(GEMV_ROWS),
                (m_tokens as u32).div_ceil(GEMV_ROWS),
            );
            (self.linear_fp8_batched_f32, grid, 0)
        };
        let mut p = [
            &mut x as *mut _ as *mut c_void,
            &mut w as *mut _ as *mut c_void,
            &mut row_scales as *mut _ as *mut c_void,
            &mut m_tokens as *mut _ as *mut c_void,
            &mut k as *mut _ as *mut c_void,
            &mut n as *mut _ as *mut c_void,
            &mut out as *mut _ as *mut c_void,
        ];
        launch_raw_smem(func, (grid.0, grid.1, 1), (256, 1, 1), smem, stream, &mut p)
    }

    /// Quantizes activation rows `x [m, k]` (stride `ldx` elements; BF16, or f32 when `x_f32`)
    /// to E4M3 codes `q [m, k]` with one f32 scale per row: `x ~= scales[r] * q`. Zero rows
    /// give zero codes; rows with NaN / Inf give zero codes and a NaN scale.
    #[allow(clippy::too_many_arguments)]
    pub fn quantize_activations(
        &self,
        stream: &CudaStream,
        mut x: u64,
        x_f32: bool,
        ldx: usize,
        m: usize,
        k: usize,
        mut q: u64,
        mut scales: u64,
    ) -> Result<(), CudaError> {
        assert!(
            k.is_multiple_of(64)
                && ldx.is_multiple_of(if x_f32 { 4 } else { 8 })
                && (x | q).is_multiple_of(16),
            "activation quantizer geometry: k {k} ldx {ldx}"
        );
        if m == 0 || k == 0 {
            return Ok(());
        }
        let func = if x_f32 {
            self.quantize_activations_f32
        } else {
            self.quantize_activations_bf16
        };
        let (mut ldx, mut k) = (ldx as i64, k as i32);
        let mut p = [
            &mut x as *mut _ as *mut c_void,
            &mut ldx as *mut _ as *mut c_void,
            &mut k as *mut _ as *mut c_void,
            &mut q as *mut _ as *mut c_void,
            &mut scales as *mut _ as *mut c_void,
        ];
        launch_raw(func, (m as u32, 1, 1), (128, 1, 1), stream, &mut p)
    }

    /// [`Self::linear_fp8_batched_bf16`] (or `_f32` when `out_f32`) in the given mode.
    /// [`Fp8GemmMode::Exact`] and every launch outside [`w8a8_eligible`] call it unchanged.
    #[allow(clippy::too_many_arguments)]
    pub fn linear_fp8_batched_mode(
        &self,
        stream: &CudaStream,
        mode: Fp8GemmMode,
        x: u64,
        mut w: u64,
        mut row_scales: u64,
        mut m_tokens: i32,
        mut k: i32,
        mut n: i32,
        mut out: u64,
        out_f32: bool,
    ) -> Result<(), CudaError> {
        let (m, ku) = (m_tokens.max(0) as usize, k.max(0) as usize);
        let scratch = match mode {
            Fp8GemmMode::FastW8A8 { scratch, scratch_bytes }
                if n > 0 && w8a8_eligible(m, ku, x, ku, w, row_scales) =>
            {
                assert!(
                    scratch.is_multiple_of(16) && scratch_bytes >= w8a8_scratch_bytes(m, ku),
                    "W8A8 scratch of {scratch_bytes} bytes for m {m} k {ku}"
                );
                scratch
            }
            _ if out_f32 => {
                return self.linear_fp8_batched_f32(stream, x, w, row_scales, m_tokens, k, n, out)
            }
            _ => return self.linear_fp8_batched_bf16(stream, x, w, row_scales, m_tokens, k, n, out),
        };
        let (mut xs, mut xq) = (scratch, scratch + w8a8_scale_bytes(m) as u64);
        self.quantize_activations(stream, x, false, ku, m, ku, xq, xs)?;
        let func = if out_f32 {
            self.fp8_gemm_w8a8_mma_f32
        } else {
            self.fp8_gemm_w8a8_mma_bf16
        };
        let tiles = (m as u32).div_ceil(W8A8_TILE) * (n as u32).div_ceil(W8A8_TILE);
        let mut p = [
            &mut xq as *mut _ as *mut c_void,
            &mut xs as *mut _ as *mut c_void,
            &mut w as *mut _ as *mut c_void,
            &mut row_scales as *mut _ as *mut c_void,
            &mut m_tokens as *mut _ as *mut c_void,
            &mut k as *mut _ as *mut c_void,
            &mut n as *mut _ as *mut c_void,
            &mut out as *mut _ as *mut c_void,
        ];
        launch_raw_smem(func, (tiles, 1, 1), (256, 1, 1), W8A8_SMEM, stream, &mut p)
    }

    pub fn linear_seg_fp8_for_m(
        &self,
        stream: &CudaStream,
        m_tokens: usize,
        mut x0: u64,
        mut x1: u64,
        mut x2: u64,
        mut k: i32,
        mut segs: GemmSegsFp8Desc,
    ) -> Result<(), CudaError> {
        assert!((1..=8).contains(&m_tokens), "invalid m_tokens {m_tokens}");
        let func = self.linear_seg_fp8[m_tokens - 1];
        let grid_x = segs
            .total_padded_rows()
            .div_ceil(GEMV_ROWS * SEG_ROWS_PER_WARP);
        if grid_x == 0 {
            return Ok(());
        }
        let mut p = [
            &mut x0 as *mut _ as *mut c_void,
            &mut x1 as *mut _ as *mut c_void,
            &mut x2 as *mut _ as *mut c_void,
            &mut k as *mut _ as *mut c_void,
            &mut segs as *mut _ as *mut c_void,
        ];
        launch_raw(func, (grid_x, 1, 1), (256, 1, 1), stream, &mut p)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernels::InklingKernels;
    use crate::{CudaContext, DeviceBuffer};

    #[test]
    fn fp8_dense_quantize_and_gemm_matches_bf16() {
        let Some(dev) = crate::test_device() else { return };
        let _ctx = CudaContext::primary(&dev).unwrap();
        let fp8k = Fp8DenseKernels::load().unwrap();
        let ik = InklingKernels::load().unwrap();
        let stream = CudaStream::new().unwrap();

        let f32_to_bf16 = |v: f32| -> u16 { (v.to_bits() >> 16) as u16 };
        let bf16_to_f32 = |u: u16| -> f32 { f32::from_bits((u as u32) << 16) };

        let n = 256usize;
        let k = 2304usize;
        let m = 8usize;

        let mut w_bf16 = DeviceBuffer::alloc_managed(n * k * 2).unwrap();
        let mut x_bf16 = DeviceBuffer::alloc_managed(m * k * 2).unwrap();
        let w_fp8 = DeviceBuffer::alloc_managed(n * k).unwrap();
        let scales = DeviceBuffer::alloc_managed(n * 4).unwrap();
        let out_ref = DeviceBuffer::alloc_managed(m * n * 4).unwrap();
        let out_fp8_f32 = DeviceBuffer::alloc_managed(m * n * 4).unwrap();
        let out_fp8_bf16 = DeviceBuffer::alloc_managed(m * n * 2).unwrap();
        let out_seg_m8 = DeviceBuffer::alloc_managed(m * n * 2).unwrap();
        let out_seg_m5 = DeviceBuffer::alloc_managed(5 * n * 2).unwrap();

        unsafe {
            let ws = w_bf16.as_host_slice_mut::<u16>();
            for (i, v) in ws.iter_mut().enumerate() {
                *v = f32_to_bf16((((i * 13 + 7) % 199) as f32 - 99.0) * 0.005);
            }
            let xs = x_bf16.as_host_slice_mut::<u16>();
            for (i, v) in xs.iter_mut().enumerate() {
                *v = f32_to_bf16((((i * 17 + 3) % 127) as f32 - 63.0) * 0.01);
            }
        }

        fp8k.quantize_bf16_to_fp8_rowwise(
            &stream,
            w_bf16.as_device_ptr(),
            n as i32,
            k as i32,
            w_fp8.as_device_ptr(),
            scales.as_device_ptr(),
        )
        .unwrap();

        ik.linear_f32_batched(
            &stream,
            x_bf16.as_device_ptr(),
            w_bf16.as_device_ptr(),
            m as i32,
            k as i32,
            n as i32,
            out_ref.as_device_ptr(),
        )
        .unwrap();
        fp8k.linear_fp8_batched_f32(
            &stream,
            x_bf16.as_device_ptr(),
            w_fp8.as_device_ptr(),
            scales.as_device_ptr(),
            m as i32,
            k as i32,
            n as i32,
            out_fp8_f32.as_device_ptr(),
        )
        .unwrap();
        fp8k.linear_fp8_batched_bf16(
            &stream,
            x_bf16.as_device_ptr(),
            w_fp8.as_device_ptr(),
            scales.as_device_ptr(),
            m as i32,
            k as i32,
            n as i32,
            out_fp8_bf16.as_device_ptr(),
        )
        .unwrap();

        let mut seg8 = GemmSegsFp8Desc::default();
        seg8.add(
            w_fp8.as_device_ptr(),
            scales.as_device_ptr(),
            out_seg_m8.as_device_ptr(),
            n as i32,
            0,
        );
        fp8k.linear_seg_fp8_for_m(
            &stream,
            8,
            x_bf16.as_device_ptr(),
            x_bf16.as_device_ptr(),
            x_bf16.as_device_ptr(),
            k as i32,
            seg8,
        )
        .unwrap();

        let mut seg5 = GemmSegsFp8Desc::default();
        seg5.add(
            w_fp8.as_device_ptr(),
            scales.as_device_ptr(),
            out_seg_m5.as_device_ptr(),
            n as i32,
            0,
        );
        fp8k.linear_seg_fp8_for_m(
            &stream,
            5,
            x_bf16.as_device_ptr(),
            x_bf16.as_device_ptr(),
            x_bf16.as_device_ptr(),
            k as i32,
            seg5,
        )
        .unwrap();

        stream.synchronize().unwrap();

        unsafe {
            let r = out_ref.as_host_slice::<f32>();
            let f = out_fp8_f32.as_host_slice::<f32>();
            let mut dot = 0.0f64;
            let mut nr = 0.0f64;
            let mut nf = 0.0f64;
            for i in 0..r.len() {
                dot += (r[i] as f64) * (f[i] as f64);
                nr += (r[i] as f64) * (r[i] as f64);
                nf += (f[i] as f64) * (f[i] as f64);
            }
            let cos = dot / (nr.sqrt() * nf.sqrt());
            assert!(cos > 0.999, "cosine similarity too low: {cos}");

            let b = out_fp8_bf16.as_host_slice::<u16>();
            for i in 0..b.len() {
                let diff = (bf16_to_f32(b[i]) - f[i]).abs();
                assert!(diff <= 0.15, "bf16 vs f32 mismatch at {i}: {diff}");
            }

            // K-invariance: M=5 and M=8 must match bit-for-bit on rows 0..5
            let s8 = out_seg_m8.as_host_slice::<u16>();
            let s5 = out_seg_m5.as_host_slice::<u16>();
            assert_eq!(&s8[..(5 * n)], s5);
        }
    }

    fn e4m3_to_f32(b: u8) -> f32 {
        let sign = if b & 0x80 != 0 { -1.0f32 } else { 1.0 };
        let e = ((b >> 3) & 0xf) as i32;
        let m = (b & 7) as f32;
        if e == 0xf && b & 7 == 7 {
            return f32::NAN;
        }
        if e == 0 {
            sign * (m / 8.0) * 2f32.powi(-6)
        } else {
            sign * (1.0 + m / 8.0) * 2f32.powi(e - 7)
        }
    }

    struct Fixture {
        x: DeviceBuffer,
        w: DeviceBuffer,
        s: DeviceBuffer,
    }

    /// Random BF16 activations `[m, k]`, BF16 weights `[n, k]` quantized on the GPU.
    fn fixture(
        fp8k: &Fp8DenseKernels,
        stream: &CudaStream,
        m: usize,
        n: usize,
        k: usize,
        seed: u64,
    ) -> Fixture {
        let mut st = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1;
        let mut rnd = move || {
            st ^= st << 13;
            st ^= st >> 7;
            st ^= st << 17;
            ((st >> 11) as f64 / (1u64 << 53) as f64) as f32 * 2.0 - 1.0
        };
        let bf = |v: f32| (v.to_bits() >> 16) as u16;
        let mut wb = DeviceBuffer::alloc_managed(n * k * 2).unwrap();
        let mut x = DeviceBuffer::alloc_managed(m * k * 2).unwrap();
        unsafe {
            for (i, v) in wb.as_host_slice_mut::<u16>().iter_mut().enumerate() {
                // Per-row magnitude spread so the row scales differ.
                *v = bf(rnd() * 0.05 * (1.0 + (i / k % 5) as f32));
            }
            for v in x.as_host_slice_mut::<u16>().iter_mut() {
                *v = bf(rnd());
            }
        }
        let w = DeviceBuffer::alloc_managed(n * k).unwrap();
        let s = DeviceBuffer::alloc_managed(n * 4).unwrap();
        fp8k.quantize_bf16_to_fp8_rowwise(
            stream,
            wb.as_device_ptr(),
            n as i32,
            k as i32,
            w.as_device_ptr(),
            s.as_device_ptr(),
        )
        .unwrap();
        stream.synchronize().unwrap();
        Fixture { x, w, s }
    }

    /// Forces the row-independent GEMV for any M (the exact FP8 dot product in f32).
    fn gemv_f32(
        fp8k: &Fp8DenseKernels,
        stream: &CudaStream,
        f: &Fixture,
        m: i32,
        k: i32,
        n: i32,
        out: u64,
    ) {
        let (mut x, mut w, mut s, mut m, mut k, mut n, mut out) = (
            f.x.as_device_ptr(),
            f.w.as_device_ptr(),
            f.s.as_device_ptr(),
            m,
            k,
            n,
            out,
        );
        let grid = (
            (n as u32).div_ceil(GEMV_ROWS),
            (m as u32).div_ceil(GEMV_ROWS),
            1,
        );
        let mut p = [
            &mut x as *mut _ as *mut c_void,
            &mut w as *mut _ as *mut c_void,
            &mut s as *mut _ as *mut c_void,
            &mut m as *mut _ as *mut c_void,
            &mut k as *mut _ as *mut c_void,
            &mut n as *mut _ as *mut c_void,
            &mut out as *mut _ as *mut c_void,
        ];
        launch_raw(
            fp8k.linear_fp8_batched_f32,
            grid,
            (256, 1, 1),
            stream,
            &mut p,
        )
        .unwrap();
    }

    #[test]
    fn fp8_dense_rows_are_bit_exact_across_m() {
        let Some(dev) = crate::test_device() else { return };
        let _ctx = CudaContext::primary(&dev).unwrap();
        let fp8k = Fp8DenseKernels::load().unwrap();
        let stream = CudaStream::new().unwrap();
        // (n, k): Inkling shapes plus odd N and K % 16 != 0 / K % 8 != 0 tails.
        for &(n, k) in &[
            (24usize, 2304usize),
            (3072, 2304),
            (2304, 3072),
            (64, 4608),
            (37, 200),
            (19, 77),
        ] {
            let f = fixture(&fp8k, &stream, 8, n, k, (n * 31 + k) as u64);
            let o8_f32 = DeviceBuffer::alloc_managed(8 * n * 4).unwrap();
            let o8_bf16 = DeviceBuffer::alloc_managed(8 * n * 2).unwrap();
            let o1_f32 = DeviceBuffer::alloc_managed(8 * n * 4).unwrap();
            let o1_bf16 = DeviceBuffer::alloc_managed(8 * n * 2).unwrap();
            let (x, w, s) = (
                f.x.as_device_ptr(),
                f.w.as_device_ptr(),
                f.s.as_device_ptr(),
            );
            let (ki, ni) = (k as i32, n as i32);
            fp8k.linear_fp8_batched_f32(&stream, x, w, s, 8, ki, ni, o8_f32.as_device_ptr())
                .unwrap();
            fp8k.linear_fp8_batched_bf16(&stream, x, w, s, 8, ki, ni, o8_bf16.as_device_ptr())
                .unwrap();
            for r in 0..8u64 {
                let xr = x + r * (k as u64) * 2;
                let of = o1_f32.as_device_ptr() + r * (n as u64) * 4;
                let ob = o1_bf16.as_device_ptr() + r * (n as u64) * 2;
                fp8k.linear_fp8_batched_f32(&stream, xr, w, s, 1, ki, ni, of)
                    .unwrap();
                fp8k.linear_fp8_batched_bf16(&stream, xr, w, s, 1, ki, ni, ob)
                    .unwrap();
            }
            // Segmented: one segment per (MT = 1 on row r) vs MT = 8.
            let seg8 = DeviceBuffer::alloc_managed(8 * n * 2).unwrap();
            let seg1 = DeviceBuffer::alloc_managed(8 * n * 2).unwrap();
            let mut d8 = GemmSegsFp8Desc::default();
            d8.add(w, s, seg8.as_device_ptr(), ni, 0);
            fp8k.linear_seg_fp8_for_m(&stream, 8, x, x, x, ki, d8)
                .unwrap();
            for r in 0..8u64 {
                let mut d1 = GemmSegsFp8Desc::default();
                d1.add(w, s, seg1.as_device_ptr() + r * (n as u64) * 2, ni, 1);
                let xr = x + r * (k as u64) * 2;
                fp8k.linear_seg_fp8_for_m(&stream, 1, 0, xr, 0, ki, d1)
                    .unwrap();
            }
            stream.synchronize().unwrap();
            unsafe {
                let (a, b) = (o8_f32.as_host_slice::<f32>(), o1_f32.as_host_slice::<f32>());
                for i in 0..8 * n {
                    assert_eq!(a[i].to_bits(), b[i].to_bits(), "f32 n={n} k={k} idx={i}");
                }
                assert_eq!(
                    o8_bf16.as_host_slice::<u16>(),
                    o1_bf16.as_host_slice::<u16>(),
                    "bf16 n={n} k={k}"
                );
                assert_eq!(
                    seg8.as_host_slice::<u16>(),
                    seg1.as_host_slice::<u16>(),
                    "seg n={n} k={k}"
                );
                // The BF16 output and the segmented kernel are the rounded f32 value.
                let bb = o8_bf16.as_host_slice::<u16>();
                let sb = seg8.as_host_slice::<u16>();
                for i in 0..8 * n {
                    let want = half_rne_bf16(a[i]);
                    assert_eq!(bb[i], want, "bf16 rounding n={n} k={k} idx={i}");
                    assert_eq!(sb[i], want, "seg rounding n={n} k={k} idx={i}");
                }
            }
        }
    }

    fn half_rne_bf16(v: f32) -> u16 {
        let b = v.to_bits();
        if v.is_nan() {
            return ((b >> 16) | 0x40) as u16;
        }
        let round = 0x7fff + ((b >> 16) & 1);
        ((b + round) >> 16) as u16
    }

    #[test]
    fn fp8_dense_mma_prefill_matches_exact_fp8() {
        let Some(dev) = crate::test_device() else { return };
        let _ctx = CudaContext::primary(&dev).unwrap();
        let fp8k = Fp8DenseKernels::load().unwrap();
        let stream = CudaStream::new().unwrap();
        let bf16_to_f32 = |u: u16| -> f32 { f32::from_bits((u as u32) << 16) };
        for &m in &[17usize, 64, 513] {
            for &n in &[24usize, 32, 64, 3072] {
                for &k in &[2304usize, 3072, 4608] {
                    assert!(use_mma(m as i32, k as i32, 0, 0));
                    let f = fixture(&fp8k, &stream, m, n, k, (m * 7919 + n * 31 + k) as u64);
                    let (x, w, s) = (
                        f.x.as_device_ptr(),
                        f.w.as_device_ptr(),
                        f.s.as_device_ptr(),
                    );
                    let reference = DeviceBuffer::alloc_managed(m * n * 4).unwrap();
                    let mma_f32 = DeviceBuffer::alloc_managed(m * n * 4).unwrap();
                    // Guard row past the end: catches out-of-bounds stores.
                    let mut mma_bf16 = DeviceBuffer::alloc_managed((m + 1) * n * 2).unwrap();
                    unsafe {
                        mma_bf16.as_host_slice_mut::<u16>()[m * n..].fill(0xabcd);
                    }
                    gemv_f32(
                        &fp8k,
                        &stream,
                        &f,
                        m as i32,
                        k as i32,
                        n as i32,
                        reference.as_device_ptr(),
                    );
                    let (mi, ki, ni) = (m as i32, k as i32, n as i32);
                    fp8k.linear_fp8_batched_f32(
                        &stream,
                        x,
                        w,
                        s,
                        mi,
                        ki,
                        ni,
                        mma_f32.as_device_ptr(),
                    )
                    .unwrap();
                    fp8k.linear_fp8_batched_bf16(
                        &stream,
                        x,
                        w,
                        s,
                        mi,
                        ki,
                        ni,
                        mma_bf16.as_device_ptr(),
                    )
                    .unwrap();
                    stream.synchronize().unwrap();
                    unsafe {
                        let r = reference.as_host_slice::<f32>();
                        let a = mma_f32.as_host_slice::<f32>();
                        let b = mma_bf16.as_host_slice::<u16>();
                        assert!(
                            b[m * n..].iter().all(|&v| v == 0xabcd),
                            "OOB store m={m} n={n} k={k}"
                        );
                        let rms = (r.iter().map(|&v| (v as f64) * (v as f64)).sum::<f64>()
                            / (m * n) as f64)
                            .sqrt();
                        let (mut dot, mut nr, mut na, mut nb, mut dotb) =
                            (0f64, 0f64, 0f64, 0f64, 0f64);
                        for i in 0..m * n {
                            let (rv, av, bv) = (r[i] as f64, a[i] as f64, bf16_to_f32(b[i]) as f64);
                            dot += rv * av;
                            dotb += rv * bv;
                            nr += rv * rv;
                            na += av * av;
                            nb += bv * bv;
                            // f32 accumulation order only: tight per-element bound.
                            let tol = 1e-5 * rms + 1e-4 * rv.abs();
                            assert!(
                                (rv - av).abs() <= tol,
                                "m={m} n={n} k={k} i={i}: {rv} vs {av}"
                            );
                        }
                        let cos = dot / (nr.sqrt() * na.sqrt());
                        let cosb = dotb / (nr.sqrt() * nb.sqrt());
                        assert!(cos >= 0.99999, "f32 cosine {cos} m={m} n={n} k={k}");
                        assert!(cosb >= 0.99999, "bf16 cosine {cosb} m={m} n={n} k={k}");

                        // Independent f64 host reference on a sample of (row, col).
                        let xs = f.x.as_host_slice::<u16>();
                        let ws = f.w.as_host_slice::<u8>();
                        let ss = f.s.as_host_slice::<f32>();
                        for j in 0..64usize {
                            let (row, col) = ((j * 977 + 3) % m, (j * 131 + 5) % n);
                            let mut acc = 0f64;
                            for kk in 0..k {
                                acc += bf16_to_f32(xs[row * k + kk]) as f64
                                    * e4m3_to_f32(ws[col * k + kk]) as f64;
                            }
                            let want = acc * ss[col] as f64;
                            let got = a[row * n + col] as f64;
                            assert!(
                                (want - got).abs() <= 1e-5 * rms + 1e-4 * want.abs(),
                                "host ref m={m} n={n} k={k} ({row},{col}): {want} vs {got}"
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn w8a8_dispatch_rule_and_scratch_size() {
        assert_eq!(Fp8GemmMode::default(), Fp8GemmMode::Exact);
        assert!(w8a8_eligible(9, 2048, 0, 2048, 0, 16));
        for (m, k, x, ldx, w, s) in [
            (8usize, 2048usize, 0u64, 2048usize, 0u64, 16u64), // decode / verify widths
            (9, 2048 + 32, 0, 2048 + 32, 0, 16),               // K % 64 != 0
            (9, 0, 0, 0, 0, 16),
            (9, 2048, 0, 2048, 0, 0), // BF16 weights
            (9, 2048, 8, 2048, 0, 16),
            (9, 2048, 0, 2048, 8, 16),
            (9, 2048, 0, 2052, 0, 16),
        ] {
            assert!(!w8a8_eligible(m, k, x, ldx, w, s), "m={m} k={k} x={x} ldx={ldx} w={w} s={s}");
        }
        assert_eq!(w8a8_scratch_bytes(9, 64), 128 + 9 * 64);
        assert_eq!(w8a8_scratch_bytes(33, 2048), 256 + 33 * 2048);
    }

    fn fast(scratch: &DeviceBuffer) -> Fp8GemmMode {
        Fp8GemmMode::FastW8A8 {
            scratch: scratch.as_device_ptr(),
            scratch_bytes: scratch.len_bytes(),
        }
    }

    /// Activation quantizer against a host reference, for BF16 and f32 inputs, including
    /// zero, tiny, NaN and Inf rows.
    #[test]
    #[ignore = "GB10: run with --ignored under the GPU lock"]
    fn gb10_w8a8_activation_quantizer_matches_host() {
        let dev = crate::test_device().expect("needs a GPU");
        let _ctx = CudaContext::primary(&dev).unwrap();
        let fp8k = Fp8DenseKernels::load().unwrap();
        let stream = CudaStream::new().unwrap();
        let (m, k) = (12usize, 2048usize);
        for x_f32 in [false, true] {
            let mut host = vec![0f32; m * k];
            for (i, v) in host.iter_mut().enumerate() {
                let t = ((i * 7919 + 13) % 2003) as f32 / 1001.0 - 1.0;
                // Truncated to BF16 precision so both input types hold the same values.
                let raw = t * t * t * 10f32.powi((i / k) as i32 - 4);
                *v = f32::from_bits(raw.to_bits() & 0xffff_0000);
            }
            host[2 * k..3 * k].fill(0.0);
            host[3 * k..4 * k].fill(1e-36);
            host[4 * k + 77] = f32::NAN;
            host[5 * k + 1234] = f32::NEG_INFINITY;
            let mut x = DeviceBuffer::alloc_managed(m * k * 4).unwrap();
            unsafe {
                if x_f32 {
                    x.as_host_slice_mut::<f32>().copy_from_slice(&host);
                } else {
                    for (d, s) in x.as_host_slice_mut::<u16>().iter_mut().zip(&host) {
                        *d = (s.to_bits() >> 16) as u16;
                    }
                }
            }
            let q = DeviceBuffer::alloc_managed(m * k).unwrap();
            let s = DeviceBuffer::alloc_managed(m * 4).unwrap();
            fp8k.quantize_activations(
                &stream, x.as_device_ptr(), x_f32, k, m, k, q.as_device_ptr(), s.as_device_ptr(),
            )
            .unwrap();
            stream.synchronize().unwrap();
            let (q, s) = unsafe { (q.as_host_slice::<u8>(), s.as_host_slice::<f32>()) };
            for r in 0..m {
                let (row, codes) = (&host[r * k..(r + 1) * k], &q[r * k..(r + 1) * k]);
                match r {
                    2 | 3 => assert!(s[r] == 1.0 && codes.iter().all(|&c| c == 0), "row {r}"),
                    4 | 5 => assert!(s[r].is_nan() && codes.iter().all(|&c| c == 0), "row {r}"),
                    _ => {
                        let amax = row.iter().fold(0f32, |a, v| a.max(v.abs()));
                        assert_eq!(s[r], amax / 448.0, "row {r}");
                        for (i, (&v, &c)) in row.iter().zip(codes).enumerate() {
                            // Half an ULP of E4M3: 2^-4 relative, 2^-10 in the subnormals.
                            let (want, got) = (v / s[r], e4m3_to_f32(c));
                            let tol = (want.abs() / 16.0).max(2f32.powi(-10)) * 1.0001;
                            assert!((want - got).abs() <= tol, "row {r} col {i}: {want} -> {got}");
                        }
                    }
                }
            }
        }
    }

    /// FAST W8A8 against EXACT: cosine, max relative error, row independence, guard rows, a
    /// host check of the tensor-core dot on the codes actually used, and EXACT fallbacks.
    #[test]
    #[ignore = "GB10: run with --ignored under the GPU lock"]
    fn gb10_fp8_w8a8_gemm_parity() {
        let dev = crate::test_device().expect("needs a GPU");
        let _ctx = CudaContext::primary(&dev).unwrap();
        let fp8k = Fp8DenseKernels::load().unwrap();
        let stream = CudaStream::new().unwrap();
        let widen = |u: u16| f32::from_bits((u as u32) << 16);
        for &(m, n, k) in &[
            (9usize, 1usize, 64usize),
            (17, 37, 128),
            (64, 128, 2048),
            (129, 255, 2048),
            (513, 2048, 4096),
            (1024, 3072, 2304),
        ] {
            let f = fixture(&fp8k, &stream, m, n, k, (m * 7919 + n * 31 + k) as u64);
            let (x, w, s) = (f.x.as_device_ptr(), f.w.as_device_ptr(), f.s.as_device_ptr());
            let (mi, ni, ki) = (m as i32, n as i32, k as i32);
            let scratch = DeviceBuffer::alloc_managed(w8a8_scratch_bytes(m, k)).unwrap();
            let exact = DeviceBuffer::alloc_managed(m * n * 4).unwrap();
            let got = DeviceBuffer::alloc_managed(m * n * 4).unwrap();
            let mut got_bf = DeviceBuffer::alloc_managed((m + 1) * n * 2).unwrap();
            let nine = DeviceBuffer::alloc_managed(9 * n * 4).unwrap();
            unsafe { got_bf.as_host_slice_mut::<u16>()[m * n..].fill(0xabcd) };
            fp8k.linear_fp8_batched_f32(&stream, x, w, s, mi, ki, ni, exact.as_device_ptr()).unwrap();
            let mode = fast(&scratch);
            // The 9-row launch goes first: the scratch must end up holding all m rows.
            for (rows, out, as_f32) in [(9, &nine, true), (mi, &got_bf, false), (mi, &got, true)] {
                fp8k.linear_fp8_batched_mode(
                    &stream, mode, x, w, s, rows, ki, ni, out.as_device_ptr(), as_f32,
                )
                .unwrap();
            }
            stream.synchronize().unwrap();
            let (e, g, b, r9) = unsafe {
                (
                    exact.as_host_slice::<f32>(), got.as_host_slice::<f32>(),
                    got_bf.as_host_slice::<u16>(), nine.as_host_slice::<f32>(),
                )
            };
            assert!(b[m * n..].iter().all(|&v| v == 0xabcd), "OOB store m={m} n={n} k={k}");
            for i in 0..9 * n {
                assert_eq!(r9[i].to_bits(), g[i].to_bits(), "row depends on M: m={m} n={n} k={k} i={i}");
            }
            let (mut dot, mut ne, mut ng, mut max_err) = (0f64, 0f64, 0f64, 0f64);
            for i in 0..m * n {
                let (ev, gv) = (e[i] as f64, g[i] as f64);
                dot += ev * gv;
                ne += ev * ev;
                ng += gv * gv;
                max_err = max_err.max((ev - gv).abs());
                assert_eq!(b[i], half_rne_bf16(g[i]), "bf16 rounding m={m} n={n} k={k} i={i}");
                assert!(widen(b[i]).is_finite());
            }
            let cos = dot / (ne.sqrt() * ng.sqrt());
            let rel = max_err / (ne / (m * n) as f64).sqrt();
            println!("W8A8 fp8_dense M={m} N={n} K={k}: cosine {cos:.7}, max |err| / rms {rel:.5}");
            assert!(cos >= 0.998, "cosine {cos} m={m} n={n} k={k}");
            let codes = unsafe { &scratch.as_host_slice::<u8>()[w8a8_scale_bytes(m)..] };
            let (xs, ws, wc) = unsafe {
                (
                    scratch.as_host_slice::<f32>(), f.s.as_host_slice::<f32>(),
                    f.w.as_host_slice::<u8>(),
                )
            };
            for j in 0..64usize {
                let (row, col) = ((j * 977 + 3) % m, (j * 131 + 5) % n);
                let (mut acc, mut mag) = (0f64, 0f64);
                for kk in 0..k {
                    let t = e4m3_to_f32(codes[row * k + kk]) as f64 * e4m3_to_f32(wc[col * k + kk]) as f64;
                    acc += t;
                    mag += t.abs();
                }
                let scale = xs[row] as f64 * ws[col] as f64;
                let (want, gv) = (acc * scale, g[row * n + col] as f64);
                assert!((want - gv).abs() <= 1e-5 * mag * scale, "m={m} n={n} k={k} ({row},{col}): {want} vs {gv}");
            }
        }
        // Everything outside the W8A8 domain is the EXACT kernel, bit for bit.
        for &(m, n, k, mode_exact) in &[(8usize, 64usize, 2048usize, false), (33, 64, 96, false), (33, 64, 2048, true)] {
            let f = fixture(&fp8k, &stream, m, n, k, 5);
            let (x, w, s) = (f.x.as_device_ptr(), f.w.as_device_ptr(), f.s.as_device_ptr());
            let scratch = DeviceBuffer::alloc_managed(w8a8_scratch_bytes(m, k)).unwrap();
            let a = DeviceBuffer::alloc_managed(m * n * 4).unwrap();
            let b = DeviceBuffer::alloc_managed(m * n * 4).unwrap();
            let mode = if mode_exact { Fp8GemmMode::Exact } else { fast(&scratch) };
            let (mi, ki, ni) = (m as i32, k as i32, n as i32);
            fp8k.linear_fp8_batched_f32(&stream, x, w, s, mi, ki, ni, a.as_device_ptr()).unwrap();
            fp8k.linear_fp8_batched_mode(&stream, mode, x, w, s, mi, ki, ni, b.as_device_ptr(), true).unwrap();
            stream.synchronize().unwrap();
            unsafe { assert_eq!(a.as_host_slice::<u32>(), b.as_host_slice::<u32>(), "fallback m={m} k={k}") };
        }
    }

    /// Warmed A B B A timing of EXACT (A) and FAST W8A8 (B, quantizer included).
    #[test]
    #[ignore = "GB10: run with --ignored --nocapture under the GPU lock"]
    fn gb10_fp8_w8a8_gemm_abba_bench() {
        use crate::CudaEvent;
        let dev = crate::test_device().expect("needs a GPU");
        let _ctx = CudaContext::primary(&dev).unwrap();
        let fp8k = Fp8DenseKernels::load().unwrap();
        let stream = CudaStream::new().unwrap();
        let (e0, e1) = (CudaEvent::new().unwrap(), CudaEvent::new().unwrap());
        for &(m, n, k) in &[(64usize, 2048usize, 2048usize), (512, 2048, 4096), (1024, 3072, 2304), (2048, 2304, 3072)] {
            let f = fixture(&fp8k, &stream, m, n, k, 11);
            let scratch = DeviceBuffer::alloc(w8a8_scratch_bytes(m, k)).unwrap();
            let out = DeviceBuffer::alloc(m * n * 2).unwrap();
            let run = |mode: Fp8GemmMode| {
                fp8k.linear_fp8_batched_mode(
                    &stream, mode, f.x.as_device_ptr(), f.w.as_device_ptr(), f.s.as_device_ptr(),
                    m as i32, k as i32, n as i32, out.as_device_ptr(), false,
                )
                .unwrap()
            };
            let (a, b) = (Fp8GemmMode::Exact, fast(&scratch));
            let time = |mode: Fp8GemmMode| {
                e0.record(&stream).unwrap();
                (0..50).for_each(|_| run(mode));
                e1.record(&stream).unwrap();
                stream.synchronize().unwrap();
                e1.elapsed_ms(&e0).unwrap() * 1e3 / 50.0
            };
            time(a);
            time(b);
            let t = [a, b, b, a].map(time);
            let (ta, tb) = ((t[0] + t[3]) / 2.0, (t[1] + t[2]) / 2.0);
            println!("ABBA fp8_dense M={m} N={n} K={k}: {t:.1?} us, EXACT {ta:.1} FAST {tb:.1} speedup {:.3}x", ta / tb);
        }
    }

    /// cuEvent microbenchmarks on real Inkling-2-Mini / DFlash2 shapes. Run with
    /// `cargo test -p bare-cuda --release fp8_dense_bench -- --ignored --nocapture`.
    /// `cold` is the median of 11 launches that each follow an L2 eviction; `warm` is the mean of back-to-back launches.
    #[test]
    #[ignore]
    fn fp8_dense_bench() {
        use crate::CudaEvent;
        let Some(dev) = crate::test_device() else { return };
        let _ctx = CudaContext::primary(&dev).unwrap();
        let fp8k = Fp8DenseKernels::load().unwrap();
        let ik = InklingKernels::load().unwrap();
        let stream = CudaStream::new().unwrap();
        let large_fp8 = std::env::var("FP8_BENCH_SKIP_LARGE").is_err();

        // Plain device memory (`cuMemAlloc`), like the engine's weight arenas.
        let upload = |bytes: Vec<u8>| {
            let mut b = DeviceBuffer::alloc(bytes.len()).unwrap();
            b.copy_from_host(&bytes, &stream).unwrap();
            stream.synchronize().unwrap();
            b
        };
        let fill_fp8 = |bytes: usize| {
            // Finite E4M3 codes only (no 0x7f / 0xff NaNs).
            upload(
                (0..bytes)
                    .map(|i| ((i.wrapping_mul(2_654_435_761) >> 7) as u8) & 0xf7)
                    .collect(),
            )
        };
        let fill_bf16 = |elems: usize| {
            upload(
                (0..elems)
                    .flat_map(|i| {
                        let f = (((i * 17 + 3) % 127) as f32 - 63.0) * 0.01;
                        ((f.to_bits() >> 16) as u16).to_le_bytes()
                    })
                    .collect(),
            )
        };
        let fill_scales = |n: usize| {
            upload(
                (0..n)
                    .flat_map(|i| (1e-3 * (1.0 + (i % 7) as f32)).to_le_bytes())
                    .collect(),
            )
        };
        // L2 eviction by a read-only sweep (no dirty lines to write back during the timed
        // launch): a 65536 x 2304 FP8 GEMV, ~6x the 24 MiB L2.
        let (flush_n, flush_k) = (65_536usize, 2304usize);
        let flush_w = DeviceBuffer::alloc(flush_n * flush_k).unwrap();
        let flush_s = DeviceBuffer::alloc(flush_n * 4).unwrap();
        let flush_x = DeviceBuffer::alloc(flush_k * 2).unwrap();
        let flush_o = DeviceBuffer::alloc(flush_n * 2).unwrap();
        let flush = || {
            fp8k.linear_fp8_batched_bf16(
                &stream,
                flush_x.as_device_ptr(),
                flush_w.as_device_ptr(),
                flush_s.as_device_ptr(),
                1,
                flush_k as i32,
                flush_n as i32,
                flush_o.as_device_ptr(),
            )
            .unwrap()
        };
        let (e0, e1) = (CudaEvent::new().unwrap(), CudaEvent::new().unwrap());
        let time = |f: &dyn Fn()| -> (f32, f32) {
            f();
            let mut colds = (0..11)
                .map(|_| {
                    flush();
                    e0.record(&stream).unwrap();
                    f();
                    e1.record(&stream).unwrap();
                    stream.synchronize().unwrap();
                    e1.elapsed_ms(&e0).unwrap()
                })
                .collect::<Vec<_>>();
            colds.sort_by(f32::total_cmp);
            let cold = colds[colds.len() / 2];
            let iters = 50;
            e0.record(&stream).unwrap();
            for _ in 0..iters {
                f();
            }
            e1.record(&stream).unwrap();
            stream.synchronize().unwrap();
            (cold, e1.elapsed_ms(&e0).unwrap() / iters as f32)
        };
        let report = |name: &str, (cold, warm): (f32, f32)| {
            println!(
                "BENCH {name:<44} cold {:>9.1} us   warm {:>9.1} us",
                cold * 1e3,
                warm * 1e3
            );
        };

        // lm_head 201024 x 2304 (f32 logits)
        {
            let (n, k) = (201_024usize, 2304usize);
            let w = fill_fp8(n * k);
            let s = fill_scales(n);
            let x = fill_bf16(8 * k);
            let out = DeviceBuffer::alloc(8 * n * 4).unwrap();
            for m in [1i32, 8] {
                let r = time(&|| {
                    fp8k.linear_fp8_batched_f32(
                        &stream,
                        x.as_device_ptr(),
                        w.as_device_ptr(),
                        s.as_device_ptr(),
                        m,
                        k as i32,
                        n as i32,
                        out.as_device_ptr(),
                    )
                    .unwrap()
                });
                report(&format!("lm_head fp8 f32 N=201024 K=2304 M={m}"), r);
            }
        }

        // linear_seg_fp8: Inkling's 8-segment attention input projections.
        {
            let k = 2304usize;
            let ns = [3072usize, 384, 3072, 24, 1024, 1024, 32, 32];
            let total: usize = ns.iter().sum();
            let w = fill_fp8(total * k);
            let s = fill_scales(total);
            let x = fill_bf16(8 * k);
            let out = DeviceBuffer::alloc(8 * total * 2).unwrap();
            let mut desc = GemmSegsFp8Desc::default();
            let mut row = 0usize;
            for (i, &n) in ns.iter().enumerate() {
                desc.add(
                    w.as_device_ptr() + (row * k) as u64,
                    s.as_device_ptr() + (row * 4) as u64,
                    out.as_device_ptr() + (8 * row * 2) as u64,
                    n as i32,
                    [0, 0, 0, 0, 1, 2, 1, 2][i],
                );
                row += n;
            }
            for m in [1usize, 8] {
                let r = time(&|| {
                    fp8k.linear_seg_fp8_for_m(
                        &stream,
                        m,
                        x.as_device_ptr(),
                        x.as_device_ptr(),
                        x.as_device_ptr(),
                        k as i32,
                        desc,
                    )
                    .unwrap()
                });
                report(&format!("linear_seg_fp8 N=7968 K=2304 M={m}"), r);
            }
        }

        // wo_ud 2304 x 3072 and DFlash2 fc 2304 x 9216.
        for (label, n, k, ms) in [
            ("wo_ud", 2304usize, 3072usize, &[1i32, 8, 512, 2048][..]),
            ("dflash2 fc", 2304, 9216, &[1024][..]),
        ] {
            let mmax = *ms.iter().max().unwrap() as usize;
            let w = fill_fp8(n * k);
            let wb = fill_bf16(n * k);
            let s = fill_scales(n);
            let x = fill_bf16(mmax * k);
            let out = DeviceBuffer::alloc(mmax * n * 2).unwrap();
            for &m in ms {
                if m <= 8 || large_fp8 {
                    let r = time(&|| {
                        fp8k.linear_fp8_batched_bf16(
                            &stream,
                            x.as_device_ptr(),
                            w.as_device_ptr(),
                            s.as_device_ptr(),
                            m,
                            k as i32,
                            n as i32,
                            out.as_device_ptr(),
                        )
                        .unwrap()
                    });
                    report(&format!("{label} fp8 bf16 N={n} K={k} M={m}"), r);
                }
                let r = time(&|| {
                    ik.linear_bf16_batched(
                        &stream,
                        x.as_device_ptr(),
                        wb.as_device_ptr(),
                        m,
                        k as i32,
                        n as i32,
                        out.as_device_ptr(),
                    )
                    .unwrap()
                });
                report(&format!("{label} BF16 ref N={n} K={k} M={m}"), r);
            }
        }
    }
}
