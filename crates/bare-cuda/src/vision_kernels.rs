use std::ffi::c_void;

use crate::{CudaError, CudaModule, CudaStream};

pub const VISION_CUBIN: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/vision.cubin"));

pub struct VisionKernels {
    _module: CudaModule,
    gemm: *mut c_void,
    pos_embed_cls: *mut c_void,
    layernorm: *mut c_void,
    rope_2d: *mut c_void,
    attn: *mut c_void,
    gelu: *mut c_void,
    layerscale_add: *mut c_void,
    spatial_pool_2x2: *mut c_void,
}

// SAFETY: `VisionKernels` holds its `CudaModule`(s) (`Send + Sync`) plus `CUfunction`
// handles looked up from it at construction; they are never mutated afterwards and
// remain valid until the owned module(s) unload on drop. Launching a function handle
// from several threads is thread-safe in the driver; launches carry their own
// parameters and stream.
unsafe impl Send for VisionKernels {}
unsafe impl Sync for VisionKernels {}

fn launch_raw(
    func: *mut c_void,
    grid: (u32, u32, u32),
    block: (u32, u32, u32),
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
            0,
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
            message: String::from("vision kernel launch failed"),
            op: "cuLaunchKernel",
        })
    }
}

impl VisionKernels {
    pub fn load() -> Result<Self, CudaError> {
        let module = CudaModule::from_cubin(VISION_CUBIN)?;
        let get = |name: &str| module.function(name).map(|f| f.raw());
        Ok(Self {
            gemm: get("vision_gemm_bf16")?,
            pos_embed_cls: get("vision_pos_embed_cls_bf16")?,
            layernorm: get("vision_layernorm_bf16")?,
            rope_2d: get("vision_rope_2d_bf16")?,
            attn: get("vision_attn_bf16")?,
            gelu: get("vision_gelu_bf16")?,
            layerscale_add: get("vision_layerscale_add_bf16")?,
            spatial_pool_2x2: get("vision_spatial_pool_2x2_bf16")?,
            _module: module,
        })
    }

    pub fn gemm(
        &self,
        stream: &CudaStream,
        mut x: u64,
        mut w: u64,
        mut bias: u64,
        mut m: i32,
        mut k: i32,
        mut n: i32,
        mut out: u64,
    ) -> Result<(), CudaError> {
        let gx = (n as u32).div_ceil(16);
        let gy = (m as u32).div_ceil(16);
        let mut p = [
            &mut x as *mut _ as *mut c_void,
            &mut w as *mut _ as *mut c_void,
            &mut bias as *mut _ as *mut c_void,
            &mut m as *mut _ as *mut c_void,
            &mut k as *mut _ as *mut c_void,
            &mut n as *mut _ as *mut c_void,
            &mut out as *mut _ as *mut c_void,
        ];
        launch_raw(self.gemm, (gx, gy, 1), (16, 16, 1), stream, &mut p)
    }

    pub fn pos_embed_cls(
        &self,
        stream: &CudaStream,
        mut hidden: u64,
        mut pos_embed: u64,
        mut cls_embed: u64,
        mut cls_pos_embed: u64,
        mut h_native: i32,
        mut w_native: i32,
        mut grid_size: i32,
        mut width: i32,
    ) -> Result<(), CudaError> {
        let rows = (1 + h_native * w_native) as u32;
        let mut p = [
            &mut hidden as *mut _ as *mut c_void,
            &mut pos_embed as *mut _ as *mut c_void,
            &mut cls_embed as *mut _ as *mut c_void,
            &mut cls_pos_embed as *mut _ as *mut c_void,
            &mut h_native as *mut _ as *mut c_void,
            &mut w_native as *mut _ as *mut c_void,
            &mut grid_size as *mut _ as *mut c_void,
            &mut width as *mut _ as *mut c_void,
        ];
        launch_raw(self.pos_embed_cls, (rows, 1, 1), (256, 1, 1), stream, &mut p)
    }

    pub fn layernorm(
        &self,
        stream: &CudaStream,
        rows: u32,
        mut x: u64,
        mut weight: u64,
        mut bias: u64,
        mut width: i32,
        mut eps: f32,
        mut out: u64,
    ) -> Result<(), CudaError> {
        let mut p = [
            &mut x as *mut _ as *mut c_void,
            &mut weight as *mut _ as *mut c_void,
            &mut bias as *mut _ as *mut c_void,
            &mut width as *mut _ as *mut c_void,
            &mut eps as *mut _ as *mut c_void,
            &mut out as *mut _ as *mut c_void,
        ];
        launch_raw(self.layernorm, (rows, 1, 1), (256, 1, 1), stream, &mut p)
    }

    pub fn rope_2d(
        &self,
        stream: &CudaStream,
        mut q: u64,
        mut k: u64,
        mut seq_len: i32,
        mut w_native: i32,
        mut num_heads: i32,
        mut head_dim: i32,
    ) -> Result<(), CudaError> {
        let total = (seq_len * num_heads * (head_dim / 2)) as u32;
        let mut p = [
            &mut q as *mut _ as *mut c_void,
            &mut k as *mut _ as *mut c_void,
            &mut seq_len as *mut _ as *mut c_void,
            &mut w_native as *mut _ as *mut c_void,
            &mut num_heads as *mut _ as *mut c_void,
            &mut head_dim as *mut _ as *mut c_void,
        ];
        launch_raw(
            self.rope_2d,
            (total.div_ceil(256), 1, 1),
            (256, 1, 1),
            stream,
            &mut p,
        )
    }

    pub fn attn(
        &self,
        stream: &CudaStream,
        mut q: u64,
        mut k: u64,
        mut v: u64,
        mut seq_len: i32,
        mut num_heads: i32,
        mut head_dim: i32,
        mut scale: f32,
        mut out: u64,
    ) -> Result<(), CudaError> {
        let mut p = [
            &mut q as *mut _ as *mut c_void,
            &mut k as *mut _ as *mut c_void,
            &mut v as *mut _ as *mut c_void,
            &mut seq_len as *mut _ as *mut c_void,
            &mut num_heads as *mut _ as *mut c_void,
            &mut head_dim as *mut _ as *mut c_void,
            &mut scale as *mut _ as *mut c_void,
            &mut out as *mut _ as *mut c_void,
        ];
        launch_raw(
            self.attn,
            (num_heads as u32, seq_len as u32, 1),
            (32, 1, 1),
            stream,
            &mut p,
        )
    }

    pub fn gelu(&self, stream: &CudaStream, mut x: u64, mut n: i32) -> Result<(), CudaError> {
        let grid = (n as u32).div_ceil(256);
        let mut p = [
            &mut x as *mut _ as *mut c_void,
            &mut n as *mut _ as *mut c_void,
        ];
        launch_raw(self.gelu, (grid, 1, 1), (256, 1, 1), stream, &mut p)
    }

    pub fn layerscale_add(
        &self,
        stream: &CudaStream,
        mut dst: u64,
        mut src: u64,
        mut gamma: u64,
        mut rows: i32,
        mut width: i32,
    ) -> Result<(), CudaError> {
        let grid = ((rows * width) as u32).div_ceil(256);
        let mut p = [
            &mut dst as *mut _ as *mut c_void,
            &mut src as *mut _ as *mut c_void,
            &mut gamma as *mut _ as *mut c_void,
            &mut rows as *mut _ as *mut c_void,
            &mut width as *mut _ as *mut c_void,
        ];
        launch_raw(self.layerscale_add, (grid, 1, 1), (256, 1, 1), stream, &mut p)
    }

    pub fn spatial_pool_2x2(
        &self,
        stream: &CudaStream,
        mut hidden: u64,
        mut rows_grid: i32,
        mut cols_grid: i32,
        mut width: i32,
        mut out: u64,
    ) -> Result<(), CudaError> {
        let grid = ((rows_grid * cols_grid * 4 * width) as u32).div_ceil(256);
        let mut p = [
            &mut hidden as *mut _ as *mut c_void,
            &mut rows_grid as *mut _ as *mut c_void,
            &mut cols_grid as *mut _ as *mut c_void,
            &mut width as *mut _ as *mut c_void,
            &mut out as *mut _ as *mut c_void,
        ];
        launch_raw(
            self.spatial_pool_2x2,
            (grid, 1, 1),
            (256, 1, 1),
            stream,
            &mut p,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{CudaContext, DeviceBuffer};

    #[test]
    fn vision_kernels_match_cpu() {
        let Some(dev) = crate::test_device() else { return };
        let _ctx = CudaContext::primary(&dev).unwrap();
        let vk = VisionKernels::load().unwrap();
        let stream = CudaStream::new().unwrap();

        let f32_to_bf16 = |v: f32| -> u16 { (v.to_bits() >> 16) as u16 };
        let bf16_to_f32 = |u: u16| -> f32 { f32::from_bits((u as u32) << 16) };

        let mut x = DeviceBuffer::alloc_managed(2 * 4 * 2).unwrap();
        let mut w = DeviceBuffer::alloc_managed(4 * 2).unwrap();
        let mut b = DeviceBuffer::alloc_managed(4 * 2).unwrap();
        let out = DeviceBuffer::alloc_managed(2 * 4 * 2).unwrap();
        unsafe {
            let xs = x.as_host_slice_mut::<u16>();
            for (i, v) in [1.0f32, 2.0, 3.0, 4.0, -1.0, 0.0, 1.0, 2.0].iter().enumerate() {
                xs[i] = f32_to_bf16(*v);
            }
            for i in 0..4 {
                w.as_host_slice_mut::<u16>()[i] = f32_to_bf16(1.0);
                b.as_host_slice_mut::<u16>()[i] = f32_to_bf16(0.5);
            }
        }
        vk.layernorm(
            &stream,
            2,
            x.as_device_ptr(),
            w.as_device_ptr(),
            b.as_device_ptr(),
            4,
            1e-5,
            out.as_device_ptr(),
        )
        .unwrap();
        stream.synchronize().unwrap();
        unsafe {
            let os = out.as_host_slice::<u16>();
            // row 0: [1,2,3,4], mean=2.5, var=1.25 -> (1-2.5)/sqrt(1.25)+0.5 = -0.8416
            let v0 = bf16_to_f32(os[0]);
            assert!((v0 - (-0.8416)).abs() < 0.02, "got {v0}");
        }
    }
}
