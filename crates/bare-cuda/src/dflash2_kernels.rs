use std::ffi::c_void;

use crate::{CudaError, CudaModule, CudaStream};

pub const DFLASH2_CUBIN: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/dflash2.cubin"));

pub struct Dflash2Kernels {
    _module: CudaModule,
    dyn_conv: *mut c_void,
    gather_shortlist: *mut c_void,
    remap_shortlist: *mut c_void,
    reference_rms: *mut c_void,
    reference_rope: *mut c_void,
    reference_swiglu: *mut c_void,
    round_head: *mut c_void,
    topk16_stage1: *mut c_void,
    topk16_stage2: *mut c_void,
    select_step: *mut c_void,
    select_step_tree: *mut c_void,
    mask_embed_fill: *mut c_void,
    rope_neox_posptr: *mut c_void,
    attn_flash_splitk_posptr: *mut c_void,
    write_context_kv: *mut c_void,
    embed_gather: *mut c_void,
    quantize_nvfp4: *mut c_void,
    linear_nvfp4: [*mut c_void; 7],
}

// SAFETY: `Dflash2Kernels` holds its `CudaModule`(s) (`Send + Sync`) plus `CUfunction`
// handles looked up from it at construction; they are never mutated afterwards and
// remain valid until the owned module(s) unload on drop. Launching a function handle
// from several threads is thread-safe in the driver; launches carry their own
// parameters and stream.
unsafe impl Send for Dflash2Kernels {}
unsafe impl Sync for Dflash2Kernels {}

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
            message: String::from("dflash2 kernel launch failed"),
            op: "cuLaunchKernel",
        })
    }
}

impl Dflash2Kernels {
    pub fn load() -> Result<Self, CudaError> {
        let module = CudaModule::from_cubin(DFLASH2_CUBIN)?;
        let get = |name: &str| module.function(name).map(|f| f.raw());
        Ok(Self {
            dyn_conv: get("dflash2_dyn_conv_bf16")?,
            gather_shortlist: get("dflash2_gather_shortlist_rows")?,
            remap_shortlist: get("dflash2_remap_shortlist_topk")?,
            reference_rms: get("dflash2_reference_rms")?,
            reference_rope: get("dflash2_reference_rope")?,
            reference_swiglu: get("dflash2_reference_swiglu")?,
            round_head: get("dflash2_round_head")?,
            topk16_stage1: get("dflash2_topk16_stage1_f32")?,
            topk16_stage2: get("dflash2_topk16_stage2_f32")?,
            select_step: get("dflash2_select_step_f32")?,
            select_step_tree: get("dflash2_select_step_tree_f32")?,
            mask_embed_fill: get("dflash2_mask_embed_fill_bf16")?,
            rope_neox_posptr: get("dflash2_rope_neox_posptr_bf16")?,
            attn_flash_splitk_posptr: get("dflash2_attn_flash_splitk_posptr_bf16")?,
            write_context_kv: get("dflash2_write_context_kv_bf16")?,
            embed_gather: get("dflash2_embed_gather_bf16")?,
            quantize_nvfp4: get("dflash2_quantize_bf16_to_nvfp4")?,
            linear_nvfp4: [
                get("dflash2_linear_nvfp4_batched_f32_m1")?,
                get("dflash2_linear_nvfp4_batched_f32_m2")?,
                get("dflash2_linear_nvfp4_batched_f32_m3")?,
                get("dflash2_linear_nvfp4_batched_f32_m4")?,
                get("dflash2_linear_nvfp4_batched_f32_m5")?,
                get("dflash2_linear_nvfp4_batched_f32_m6")?,
                get("dflash2_linear_nvfp4_batched_f32_m7")?,
            ],
            _module: module,
        })
    }

    pub fn gather_shortlist_rows(
        &self,
        stream: &CudaStream,
        mut destination: u64,
        mut source: u64,
        mut ids: u64,
        mut count: i32,
        mut width_words: i32,
    ) -> Result<(), CudaError> {
        let blocks = (count as u32 * width_words as u32).div_ceil(256);
        let mut params = [
            &mut destination as *mut _ as *mut c_void,
            &mut source as *mut _ as *mut c_void,
            &mut ids as *mut _ as *mut c_void,
            &mut count as *mut _ as *mut c_void,
            &mut width_words as *mut _ as *mut c_void,
        ];
        launch_raw(self.gather_shortlist, (blocks, 1, 1), (256, 1, 1), stream, &mut params)
    }

    pub fn remap_shortlist_topk(
        &self,
        stream: &CudaStream,
        mut top_ids: u64,
        mut ids: u64,
        mut count: i32,
        mut top_count: i32,
    ) -> Result<(), CudaError> {
        let mut params = [
            &mut top_ids as *mut _ as *mut c_void,
            &mut ids as *mut _ as *mut c_void,
            &mut count as *mut _ as *mut c_void,
            &mut top_count as *mut _ as *mut c_void,
        ];
        launch_raw(self.remap_shortlist, (1, 1, 1), (128, 1, 1), stream, &mut params)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn reference_rms(
        &self, stream: &CudaStream, rows: u32, mut x: u64, mut weights: u64,
        mut width: i32, mut eps: f32, mut output: u64,
    ) -> Result<(), CudaError> {
        let mut params = [
            &mut x as *mut _ as *mut c_void, &mut weights as *mut _ as *mut c_void,
            &mut output as *mut _ as *mut c_void, &mut width as *mut _ as *mut c_void,
            &mut eps as *mut _ as *mut c_void,
        ];
        launch_raw(self.reference_rms, (rows, 1, 1), (256, 1, 1), stream, &mut params)
    }

    pub fn reference_swiglu(
        &self, stream: &CudaStream, mut gate: u64, mut up: u64, mut count: i32,
    ) -> Result<(), CudaError> {
        let mut params = [
            &mut gate as *mut _ as *mut c_void, &mut up as *mut _ as *mut c_void,
            &mut count as *mut _ as *mut c_void,
        ];
        launch_raw(self.reference_swiglu, ((count as u32).div_ceil(256), 1, 1), (256, 1, 1), stream, &mut params)
    }

    pub fn round_head_logits(
        &self, stream: &CudaStream, mut logits: u64, mut count: i32,
    ) -> Result<(), CudaError> {
        let mut params = [
            &mut logits as *mut _ as *mut c_void, &mut count as *mut _ as *mut c_void,
        ];
        launch_raw(self.round_head, ((count as u32).div_ceil(256), 1, 1), (256, 1, 1), stream, &mut params)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn dyn_conv(
        &self,
        stream: &CudaStream,
        mut out: u64,
        mut x: u64,
        mut base_kernel: u64,
        mut delta_w: u64,
        mut n: i32,
        mut d: i32,
        mut g: i32,
        mut group_size: i32,
        mut stage: i32,
    ) -> Result<(), CudaError> {
        if n <= 0 || d <= 0 {
            return Ok(());
        }
        let gx = (d as u32).div_ceil(256);
        let gy = n as u32;
        let mut p = [
            &mut out as *mut _ as *mut c_void,
            &mut x as *mut _ as *mut c_void,
            &mut base_kernel as *mut _ as *mut c_void,
            &mut delta_w as *mut _ as *mut c_void,
            &mut n as *mut _ as *mut c_void,
            &mut d as *mut _ as *mut c_void,
            &mut g as *mut _ as *mut c_void,
            &mut group_size as *mut _ as *mut c_void,
            &mut stage as *mut _ as *mut c_void,
        ];
        launch_raw(self.dyn_conv, (gx, gy, 1), (256, 1, 1), stream, &mut p)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn topk16(
        &self,
        stream: &CudaStream,
        mut top_vals: u64,
        mut top_ids: u64,
        mut stage1_vals: u64,
        mut stage1_ids: u64,
        mut logits: u64,
        rows: i32,
        mut vocab: i32,
        mut num_chunks: i32,
    ) -> Result<(), CudaError> {
        if rows <= 0 {
            return Ok(());
        }
        let mut p1 = [
            &mut stage1_vals as *mut _ as *mut c_void,
            &mut stage1_ids as *mut _ as *mut c_void,
            &mut logits as *mut _ as *mut c_void,
            &mut vocab as *mut _ as *mut c_void,
            &mut num_chunks as *mut _ as *mut c_void,
        ];
        launch_raw(
            self.topk16_stage1,
            (num_chunks as u32, rows as u32, 1),
            (256, 1, 1),
            stream,
            &mut p1,
        )?;
        let mut num_candidates = num_chunks * 16;
        let mut p2 = [
            &mut top_vals as *mut _ as *mut c_void,
            &mut top_ids as *mut _ as *mut c_void,
            &mut stage1_vals as *mut _ as *mut c_void,
            &mut stage1_ids as *mut _ as *mut c_void,
            &mut num_candidates as *mut _ as *mut c_void,
        ];
        launch_raw(
            self.topk16_stage2,
            (rows as u32, 1, 1),
            (256, 1, 1),
            stream,
            &mut p2,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn select_step(
        &self,
        stream: &CudaStream,
        mut out_tokens: u64,
        mut out_scores: u64,
        mut top_ids: u64,
        mut top_vals: u64,
        mut h_proj: u64,
        mut pred_cb: u64,
        mut succ_cb: u64,
        mut softcap: f32,
        mut m: i32,
    ) -> Result<(), CudaError> {
        if m <= 0 {
            return Ok(());
        }
        let mut p = [
            &mut out_tokens as *mut _ as *mut c_void,
            &mut out_scores as *mut _ as *mut c_void,
            &mut top_ids as *mut _ as *mut c_void,
            &mut top_vals as *mut _ as *mut c_void,
            &mut h_proj as *mut _ as *mut c_void,
            &mut pred_cb as *mut _ as *mut c_void,
            &mut succ_cb as *mut _ as *mut c_void,
            &mut softcap as *mut _ as *mut c_void,
            &mut m as *mut _ as *mut c_void,
        ];
        launch_raw(self.select_step, (1, 1, 1), (256, 1, 1), stream, &mut p)
    }

    /// `select_step` plus per-step runner-up, its greedy successor and the top-1 / top-2
    /// margin, written to `tree_out` (i32 [0..8) alt, [8..16) alt successor or -1,
    /// f32 [16..24) margin).
    #[allow(clippy::too_many_arguments)]
    pub fn select_step_tree(
        &self,
        stream: &CudaStream,
        mut out_tokens: u64,
        mut out_scores: u64,
        mut tree_out: u64,
        mut top_ids: u64,
        mut top_vals: u64,
        mut h_proj: u64,
        mut pred_cb: u64,
        mut succ_cb: u64,
        mut softcap: f32,
        mut m: i32,
    ) -> Result<(), CudaError> {
        if m <= 0 || m > 8 {
            return Ok(());
        }
        let mut p = [
            &mut out_tokens as *mut _ as *mut c_void,
            &mut out_scores as *mut _ as *mut c_void,
            &mut tree_out as *mut _ as *mut c_void,
            &mut top_ids as *mut _ as *mut c_void,
            &mut top_vals as *mut _ as *mut c_void,
            &mut h_proj as *mut _ as *mut c_void,
            &mut pred_cb as *mut _ as *mut c_void,
            &mut succ_cb as *mut _ as *mut c_void,
            &mut softcap as *mut _ as *mut c_void,
            &mut m as *mut _ as *mut c_void,
        ];
        launch_raw(self.select_step_tree, (1, 1, 1), (256, 1, 1), stream, &mut p)
    }

    pub fn mask_embed_fill(
        &self,
        stream: &CudaStream,
        mut out: u64,
        mut embed_table: u64,
        mut anchor_token: i32,
        mut mask_token: i32,
        mut b: i32,
        mut d: i32,
    ) -> Result<(), CudaError> {
        if b <= 0 || d <= 0 {
            return Ok(());
        }
        let gx = (d as u32).div_ceil(256);
        let mut p = [
            &mut out as *mut _ as *mut c_void,
            &mut embed_table as *mut _ as *mut c_void,
            &mut anchor_token as *mut _ as *mut c_void,
            &mut mask_token as *mut _ as *mut c_void,
            &mut b as *mut _ as *mut c_void,
            &mut d as *mut _ as *mut c_void,
        ];
        launch_raw(self.mask_embed_fill, (gx, b as u32, 1), (256, 1, 1), stream, &mut p)
    }

    pub fn rope_neox_posptr(
        &self,
        stream: &CudaStream,
        mut x: u64,
        mut base_pos: u64,
        mut m_tokens: i32,
        mut n_heads: i32,
        mut head_dim: i32,
        mut rope_theta: f32,
    ) -> Result<(), CudaError> {
        let total = (m_tokens * n_heads * (head_dim / 2)) as u32;
        let mut p = [
            &mut x as *mut _ as *mut c_void,
            &mut base_pos as *mut _ as *mut c_void,
            &mut m_tokens as *mut _ as *mut c_void,
            &mut n_heads as *mut _ as *mut c_void,
            &mut head_dim as *mut _ as *mut c_void,
            &mut rope_theta as *mut _ as *mut c_void,
        ];
        launch_raw(
            self.rope_neox_posptr,
            (total.div_ceil(256), 1, 1),
            (256, 1, 1),
            stream,
            &mut p,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn reference_rope(
        &self,
        stream: &CudaStream,
        mut x: u64,
        position: (u64, i32),
        mut m_tokens: i32,
        mut n_heads: i32,
        mut head_dim: i32,
        mut rope_theta: f32,
    ) -> Result<(), CudaError> {
        let (mut pos_ptr, mut fixed) = position;
        let total = (m_tokens * n_heads * (head_dim / 2)) as u32;
        let mut p = [
            &mut x as *mut _ as *mut c_void,
            &mut pos_ptr as *mut _ as *mut c_void,
            &mut m_tokens as *mut _ as *mut c_void,
            &mut n_heads as *mut _ as *mut c_void,
            &mut head_dim as *mut _ as *mut c_void,
            &mut rope_theta as *mut _ as *mut c_void,
            &mut fixed as *mut _ as *mut c_void,
        ];
        launch_raw(
            self.reference_rope,
            (total.div_ceil(256), 1, 1),
            (256, 1, 1),
            stream,
            &mut p,
        )
    }

    pub fn attn_flash_splitk_posptr(
        &self,
        stream: &CudaStream,
        mut q: u64,
        mut k_ctx: u64,
        mut v_ctx: u64,
        mut k_blk: u64,
        mut v_blk: u64,
        mut ctx_len: u64,
        mut blk_len: i32,
        mut num_q_heads: i32,
        mut num_kv_heads: i32,
        mut window_size: i32,
        mut num_splits: i32,
        mut attn_scale: f32,
        mut part_out: u64,
        mut part_m: u64,
        mut part_l: u64,
        mut kv_cap: i32,
    ) -> Result<(), CudaError> {
        let g = num_q_heads / num_kv_heads;
        if g <= 0 || blk_len <= 0 || 32 * g > 1024 {
            return Err(CudaError {
                code: -1,
                name: String::from("DFLASH2_ATTN_SHAPE"),
                message: format!("unsupported GQA shape: {num_q_heads} q heads / {num_kv_heads} kv heads, block {blk_len}"),
                op: "dflash2_attn_flash_splitk_posptr",
            });
        }
        // Whole block in one CTA when it fits (the historical launch); otherwise token
        // groups along grid z (e.g. 8 query heads per KV head x 8 block tokens).
        let toks_per_cta = (1024 / (32 * g)).min(blk_len);
        let threads = (32 * g * toks_per_cta) as u32;
        let groups = (blk_len as u32).div_ceil(toks_per_cta as u32);
        let mut p = [
            &mut q as *mut _ as *mut c_void,
            &mut k_ctx as *mut _ as *mut c_void,
            &mut v_ctx as *mut _ as *mut c_void,
            &mut k_blk as *mut _ as *mut c_void,
            &mut v_blk as *mut _ as *mut c_void,
            &mut ctx_len as *mut _ as *mut c_void,
            &mut blk_len as *mut _ as *mut c_void,
            &mut num_q_heads as *mut _ as *mut c_void,
            &mut num_kv_heads as *mut _ as *mut c_void,
            &mut window_size as *mut _ as *mut c_void,
            &mut num_splits as *mut _ as *mut c_void,
            &mut attn_scale as *mut _ as *mut c_void,
            &mut part_out as *mut _ as *mut c_void,
            &mut part_m as *mut _ as *mut c_void,
            &mut part_l as *mut _ as *mut c_void,
            &mut kv_cap as *mut _ as *mut c_void,
        ];
        launch_raw(
            self.attn_flash_splitk_posptr,
            (num_kv_heads as u32, num_splits as u32, groups),
            (threads, 1, 1),
            stream,
            &mut p,
        )
    }

    pub fn write_context_kv(
        &self,
        stream: &CudaStream,
        mut k: u64,
        mut v: u64,
        mut k_cache: u64,
        mut v_cache: u64,
        mut base_pos: i32,
        mut m_tokens: i32,
        mut kv_dim: i32,
        mut kv_cap: i32,
    ) -> Result<(), CudaError> {
        let grid_x = (kv_dim as u32).div_ceil(256);
        let mut p = [
            &mut k as *mut _ as *mut c_void,
            &mut v as *mut _ as *mut c_void,
            &mut k_cache as *mut _ as *mut c_void,
            &mut v_cache as *mut _ as *mut c_void,
            &mut base_pos as *mut _ as *mut c_void,
            &mut m_tokens as *mut _ as *mut c_void,
            &mut kv_dim as *mut _ as *mut c_void,
            &mut kv_cap as *mut _ as *mut c_void,
        ];
        launch_raw(
            self.write_context_kv,
            (grid_x, m_tokens as u32, 1),
            (256, 1, 1),
            stream,
            &mut p,
        )
    }

    /// `out[i] = embed_table[ids[i]]` for `i < n` (raw BF16 rows of width `d`).
    pub fn embed_gather(
        &self,
        stream: &CudaStream,
        mut out: u64,
        mut embed_table: u64,
        mut ids: u64,
        mut n: i32,
        mut d: i32,
    ) -> Result<(), CudaError> {
        let mut p = [
            &mut out as *mut _ as *mut c_void,
            &mut embed_table as *mut _ as *mut c_void,
            &mut ids as *mut _ as *mut c_void,
            &mut n as *mut _ as *mut c_void,
            &mut d as *mut _ as *mut c_void,
        ];
        launch_raw(self.embed_gather, ((d as u32).div_ceil(256), n as u32, 1), (256, 1, 1), stream, &mut p)
    }

    pub fn quantize_bf16_to_nvfp4(
        &self,
        stream: &CudaStream,
        mut weight: u64,
        n: i32,
        mut k: i32,
        mut packed: u64,
        mut block_scales: u64,
        mut row_scales: u64,
    ) -> Result<(), CudaError> {
        nvfp4_head_shape(n, k, 1)?;
        let mut p = [
            &mut weight as *mut _ as *mut c_void,
            &mut k as *mut _ as *mut c_void,
            &mut packed as *mut _ as *mut c_void,
            &mut block_scales as *mut _ as *mut c_void,
            &mut row_scales as *mut _ as *mut c_void,
        ];
        launch_raw(self.quantize_nvfp4, (n as u32, 1, 1), (128, 1, 1), stream, &mut p)
    }

    pub fn linear_nvfp4_batched_f32(
        &self,
        stream: &CudaStream,
        mut x: u64,
        mut packed: u64,
        mut block_scales: u64,
        mut row_scales: u64,
        m: i32,
        mut k: i32,
        mut n: i32,
        mut out: u64,
    ) -> Result<(), CudaError> {
        nvfp4_head_shape(n, k, m)?;
        let mut p = [
            &mut x as *mut _ as *mut c_void,
            &mut packed as *mut _ as *mut c_void,
            &mut block_scales as *mut _ as *mut c_void,
            &mut row_scales as *mut _ as *mut c_void,
            &mut k as *mut _ as *mut c_void,
            &mut n as *mut _ as *mut c_void,
            &mut out as *mut _ as *mut c_void,
        ];
        launch_raw(
            self.linear_nvfp4[(m - 1) as usize],
            ((n as u32).div_ceil(8), 1, 1),
            (256, 1, 1),
            stream,
            &mut p,
        )
    }
}

fn nvfp4_head_shape(n: i32, k: i32, m: i32) -> Result<(), CudaError> {
    if n > 0 && k > 0 && k % 16 == 0 && (1..=7).contains(&m) {
        return Ok(());
    }
    Err(CudaError {
        code: -1,
        name: "SHAPE".into(),
        message: format!("NVFP4 head needs N > 0, positive K divisible by 16 and 1 <= M <= 7 (M={m}, N={n}, K={k})"),
        op: "dflash2 NVFP4 head",
    })

}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{CudaContext, DeviceBuffer};

    fn f32_to_bf16(v: f32) -> u16 {
        let bits = v.to_bits();
        let round = 0x7FFFu32 + ((bits >> 16) & 1);
        ((bits.wrapping_add(round)) >> 16) as u16
    }

    fn bf16_to_f32(b: u16) -> f32 {
        f32::from_bits((b as u32) << 16)
    }

    fn upload<T: Copy>(stream: &CudaStream, data: &[T]) -> DeviceBuffer {
        let bytes = std::mem::size_of_val(data);
        let mut buf = DeviceBuffer::alloc(bytes.max(4)).expect("alloc");
        let raw = unsafe { std::slice::from_raw_parts(data.as_ptr() as *const u8, bytes) };
        buf.copy_from_host(raw, stream).expect("upload");
        buf
    }

    fn download<T: Copy + Default>(stream: &CudaStream, buf: &DeviceBuffer, len: usize) -> Vec<T> {
        let mut out = vec![T::default(); len];
        let bytes = std::mem::size_of_val(out.as_slice());
        let raw = unsafe { std::slice::from_raw_parts_mut(out.as_mut_ptr() as *mut u8, bytes) };
        buf.copy_to_host(raw, stream).expect("download");
        stream.synchronize().expect("sync");
        out
    }

    #[test]
    fn dflash2_dyn_conv_matches_cpu() {
        let Some(dev) = crate::test_device() else { return };
        let _ctx = CudaContext::primary(&dev).expect("cuda init");
        let stream = CudaStream::new().expect("stream");
        let kernels = Dflash2Kernels::load().expect("load dflash2 cubin");

        let n = 8usize;
        let d = 64usize;
        let group_size = 16usize;
        let g = d / group_size;

        let mut x = vec![0u16; n * d];
        for i in 0..n {
            for j in 0..d {
                x[i * d + j] = f32_to_bf16((((i * 17 + j * 13) % 41) as f32 - 20.0) * 0.05);
            }
        }
        let mut base = vec![0u16; 2 * 2 * d];
        for s in 0..2 {
            for t in 0..2 {
                for j in 0..d {
                    let val = if t == 0 { 1.0 } else { 0.1 } + ((s * 7 + j * 3) % 11) as f32 * 0.02;
                    base[(s * 2 + t) * d + j] = f32_to_bf16(val);
                }
            }
        }
        let mut dw = vec![0u16; n * 2 * 2 * g];
        for i in 0..n {
            for s in 0..2 {
                for t in 0..2 {
                    for gr in 0..g {
                        dw[((i * 2 + s) * 2 + t) * g + gr] =
                            f32_to_bf16((((i + s + t + gr) % 9) as f32 - 4.0) * 0.03);
                    }
                }
            }
        }

        let d_x = upload(&stream, &x);
        let d_base = upload(&stream, &base);
        let d_dw = upload(&stream, &dw);
        let d_out = DeviceBuffer::alloc(n * d * 2).expect("alloc out");

        for stage in 0..2 {
            kernels
                .dyn_conv(
                    &stream,
                    d_out.ptr,
                    d_x.ptr,
                    d_base.ptr,
                    d_dw.ptr,
                    n as i32,
                    d as i32,
                    g as i32,
                    group_size as i32,
                    stage as i32,
                )
                .expect("dyn_conv");
            let gpu: Vec<u16> = download(&stream, &d_out, n * d);

            for i in 0..n {
                for j in 0..d {
                    let gr = j / group_size;
                    let w0 = bf16_to_f32(base[(stage * 2) * d + j])
                        + bf16_to_f32(dw[((i * 2 + stage) * 2) * g + gr]);
                    let mut acc = w0 * bf16_to_f32(x[i * d + j]);
                    if i > 0 {
                        let w1 = bf16_to_f32(base[(stage * 2 + 1) * d + j])
                            + bf16_to_f32(dw[((i * 2 + stage) * 2 + 1) * g + gr]);
                        acc += w1 * bf16_to_f32(x[(i - 1) * d + j]);
                    }
                    let got = bf16_to_f32(gpu[i * d + j]);
                    let exp = bf16_to_f32(f32_to_bf16(acc));
                    assert!(
                        (got - exp).abs() <= 1e-2,
                        "stage={stage} i={i} j={j} got={got} exp={exp}"
                    );
                }
            }
        }
    }

    #[test]
    fn dflash2_topk16_and_selector_match_cpu() {
        let Some(dev) = crate::test_device() else { return };
        let _ctx = CudaContext::primary(&dev).expect("cuda init");
        let stream = CudaStream::new().expect("stream");
        let kernels = Dflash2Kernels::load().expect("load dflash2 cubin");

        let m = 7usize;
        let vocab = 200057usize;
        let num_chunks = 64usize;
        let rank = 256usize;
        let softcap = 30.0f32;

        let mut logits = vec![-5.0f32; m * vocab];
        for r in 0..m {
            for k in 0..24usize {
                let idx = (r * 1337 + k * 7919 + 42) % vocab;
                logits[r * vocab + idx] = 10.0 - (k as f32) * 0.37;
            }
        }

        let d_logits = upload(&stream, &logits);
        let d_s1_v = DeviceBuffer::alloc(m * num_chunks * 16 * 4).expect("s1v");
        let d_s1_i = DeviceBuffer::alloc(m * num_chunks * 16 * 4).expect("s1i");
        let d_top_v = DeviceBuffer::alloc(m * 16 * 4).expect("tv");
        let d_top_i = DeviceBuffer::alloc(m * 16 * 4).expect("ti");

        kernels
            .topk16(
                &stream,
                d_top_v.ptr,
                d_top_i.ptr,
                d_s1_v.ptr,
                d_s1_i.ptr,
                d_logits.ptr,
                m as i32,
                vocab as i32,
                num_chunks as i32,
            )
            .expect("topk16");

        let gpu_vals: Vec<f32> = download(&stream, &d_top_v, m * 16);
        let gpu_ids: Vec<i32> = download(&stream, &d_top_i, m * 16);

        for r in 0..m {
            let mut pairs: Vec<(f32, i32)> = (0..vocab)
                .map(|v| (logits[r * vocab + v], v as i32))
                .collect();
            pairs.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
            for k in 0..16 {
                assert_eq!(gpu_ids[r * 16 + k], pairs[k].1, "row={r} k={k}");
                assert!((gpu_vals[r * 16 + k] - pairs[k].0).abs() < 1e-5);
            }
        }

        let h_proj: Vec<u16> = (0..m * rank)
            .map(|i| f32_to_bf16((((i * 7) % 19) as f32 - 9.0) * 0.05))
            .collect();
        let mut pred_cb = vec![0u16; vocab * rank];
        let mut succ_cb = vec![0u16; vocab * rank];
        for i in 0..vocab {
            for r in 0..4 {
                pred_cb[i * rank + r] = f32_to_bf16(((i + r) % 13) as f32 * 0.1);
                succ_cb[i * rank + r] = f32_to_bf16(((i * 3 + r) % 11) as f32 * 0.1);
            }
        }

        let anchor = 123i32;
        let mut out_tokens_init = vec![0i32; m + 1];
        out_tokens_init[0] = anchor;
        let d_out_tokens = upload(&stream, &out_tokens_init);
        let d_out_scores = DeviceBuffer::alloc(m * 16 * 4).expect("scores");
        let d_h_proj = upload(&stream, &h_proj);
        let d_pred_cb = upload(&stream, &pred_cb);
        let d_succ_cb = upload(&stream, &succ_cb);

        kernels
            .select_step(
                &stream,
                d_out_tokens.ptr,
                d_out_scores.ptr,
                d_top_i.ptr,
                d_top_v.ptr,
                d_h_proj.ptr,
                d_pred_cb.ptr,
                d_succ_cb.ptr,
                softcap,
                m as i32,
            )
            .expect("select_step");

        let gpu_tokens: Vec<i32> = download(&stream, &d_out_tokens, m + 1);
        let gpu_scores: Vec<f32> = download(&stream, &d_out_scores, m * 16);

        let mut prev = anchor;
        for p in 0..m {
            let mut best_s = f32::NEG_INFINITY;
            let mut best_id = i32::MAX;
            for j in 0..16 {
                let cand = gpu_ids[p * 16 + j];
                let mut dot = 0.0f32;
                for r in 0..rank {
                    let q = bf16_to_f32(pred_cb[prev as usize * rank + r])
                        * bf16_to_f32(h_proj[p * rank + r]);
                    dot += q * bf16_to_f32(succ_cb[cand as usize * rank + r]);
                }
                let mut sc = gpu_vals[p * 16 + j] + dot;
                if softcap > 0.0 {
                    sc = softcap * (sc / softcap).tanh();
                }
                assert!(
                    (gpu_scores[p * 16 + j] - sc).abs() < 1e-3,
                    "p={p} j={j} got={} exp={sc}",
                    gpu_scores[p * 16 + j]
                );
                if sc > best_s || (sc == best_s && cand < best_id) {
                    best_s = sc;
                    best_id = cand;
                }
            }
            assert_eq!(gpu_tokens[p + 1], best_id, "step {p}");
            prev = best_id;
        }
    }

    #[test]
    fn dflash2_position_graph_replays_with_bit_exact_rope_and_attention() {
        let Some(dev) = crate::test_device() else { return };
        let _ctx = CudaContext::primary(&dev).unwrap();
        let stream = CudaStream::new_non_blocking().unwrap();
        let position_kernels = Dflash2Kernels::load().unwrap();
        let reference = crate::dspark_kernels::DsparkKernels::load().unwrap();
        let (blk, q_heads, kv_heads, dim, splits, window) = (4, 4, 2, 128, 8, 33);
        let q_len = (blk * q_heads * dim) as usize;
        let ctx_len = (57 * kv_heads * dim) as usize;
        let block_len = (blk * kv_heads * dim) as usize;
        let sequence = |n, salt| (0..n).map(|i| {
            f32_to_bf16((((i * 131 + salt) % 127) as f32 - 63.0) / 131.0)
        }).collect::<Vec<_>>();
        let q_bits = sequence(q_len, 1);
        let q = upload(&stream, &q_bits);
        let reference_q = upload(&stream, &q_bits);
        let k = upload(&stream, &sequence(ctx_len, 5));
        let v = upload(&stream, &sequence(ctx_len, 17));
        let bk = upload(&stream, &sequence(block_len, 27));
        let bv = upload(&stream, &sequence(block_len, 36));
        let mut pos = DeviceBuffer::alloc_managed(4).unwrap();
        let rows = (blk * q_heads * splits) as usize;
        let sizes = [rows * dim as usize, rows, rows];
        let partials = || sizes.map(|len| DeviceBuffer::alloc(len * 4).unwrap());
        let got = partials();
        let want = partials();
        let scale = (dim as f32).powf(-0.5);

        let graph = crate::CudaGraphExec::capture(&stream, || {
            position_kernels.rope_neox_posptr(
                &stream, q.as_device_ptr(), pos.as_device_ptr(), blk, q_heads, dim, 10000.0,
            )?;
            position_kernels.attn_flash_splitk_posptr(
                &stream, q.as_device_ptr(), k.as_device_ptr(), v.as_device_ptr(),
                bk.as_device_ptr(), bv.as_device_ptr(), pos.as_device_ptr(),
                blk, q_heads, kv_heads, window, splits, scale,
                got[0].as_device_ptr(), got[1].as_device_ptr(), got[2].as_device_ptr(), 0,
            )
        }).unwrap();
        let q_bytes = unsafe { std::slice::from_raw_parts(q_bits.as_ptr().cast::<u8>(), q_len * 2) };
        let (mut q, mut reference_q) = (q, reference_q);
        for position in [0, 11, 57] {
            q.copy_from_host(q_bytes, &stream).unwrap();
            reference_q.copy_from_host(q_bytes, &stream).unwrap();
            unsafe { pos.as_host_slice_mut::<i32>()[0] = position };
            graph.launch(&stream).unwrap();
            reference.rope_neox(
                &stream, reference_q.as_device_ptr(), position, blk, q_heads, dim, 10000.0,
            ).unwrap();
            reference.dspark_attn_flash_splitk(
                &stream, reference_q.as_device_ptr(), k.as_device_ptr(), v.as_device_ptr(),
                bk.as_device_ptr(), bv.as_device_ptr(), position, blk, q_heads, kv_heads, window,
                splits, scale, want[0].as_device_ptr(), want[1].as_device_ptr(), want[2].as_device_ptr(),
            ).unwrap();
            assert_eq!(download::<u16>(&stream, &q, q_len), download::<u16>(&stream, &reference_q, q_len));
            for i in 0..sizes.len() {
                assert_eq!(download::<u32>(&stream, &got[i], sizes[i]), download::<u32>(&stream, &want[i], sizes[i]));
            }
        }
    }

    /// Context written through `write_context_kv` into a `cap`-slot ring and read with
    /// `kv_cap = cap` gives bit-identical attention partials to a linear cache, including
    /// positions that wrapped the ring several times.
    #[test]
    fn dflash2_ring_kv_matches_linear_bit_exact() {
        let Some(dev) = crate::test_device() else { return };
        let _ctx = CudaContext::primary(&dev).unwrap();
        let stream = CudaStream::new().unwrap();
        let kernels = Dflash2Kernels::load().unwrap();
        let (blk, q_heads, kv_heads, dim, splits) = (8i32, 32i32, 8i32, 128i32, 8i32);
        let (cap, total) = (48usize, 301usize);
        let kv_dim = (kv_heads * dim) as usize;
        let sequence = |n: usize, salt: usize| {
            (0..n).map(|i| f32_to_bf16((((i * 131 + salt) % 127) as f32 - 63.0) / 97.0)).collect::<Vec<u16>>()
        };
        let k_all = sequence(total * kv_dim, 5);
        let v_all = sequence(total * kv_dim, 17);
        let k_lin = upload(&stream, &k_all);
        let v_lin = upload(&stream, &v_all);
        let k_ring = DeviceBuffer::alloc(cap * kv_dim * 2).unwrap();
        let v_ring = DeviceBuffer::alloc(cap * kv_dim * 2).unwrap();
        let q = upload(&stream, &sequence((blk * q_heads * dim) as usize, 1));
        let bk = upload(&stream, &sequence(blk as usize * kv_dim, 27));
        let bv = upload(&stream, &sequence(blk as usize * kv_dim, 36));
        let rows = (blk * q_heads * splits) as usize;
        let sizes = [rows * dim as usize, rows, rows];
        let partials = || sizes.map(|len| DeviceBuffer::alloc(len * 4).unwrap());
        let (got, want) = (partials(), partials());
        let mut pos = DeviceBuffer::alloc_managed(4).unwrap();
        let scale = (dim as f32).powf(-0.5);
        let mut written = 0usize;
        // Commit in uneven chunks (as prefill + verify commits do) and attend after each.
        for end in [5usize, 47, 48, 49, 96, 130, 200, 301] {
            let m = end - written;
            let src = |buf: &DeviceBuffer| buf.as_device_ptr() + (written * kv_dim * 2) as u64;
            kernels
                .write_context_kv(&stream, src(&k_lin), src(&v_lin), k_ring.as_device_ptr(), v_ring.as_device_ptr(),
                    written as i32, m as i32, kv_dim as i32, cap as i32)
                .unwrap();
            written = end;
            unsafe { pos.as_host_slice_mut::<i32>()[0] = end as i32 };
            for (cache, kv_cap, out) in [((&k_lin, &v_lin), 0, &want), ((&k_ring, &v_ring), cap as i32, &got)] {
                kernels
                    .attn_flash_splitk_posptr(
                        &stream, q.as_device_ptr(), cache.0.as_device_ptr(), cache.1.as_device_ptr(),
                        bk.as_device_ptr(), bv.as_device_ptr(), pos.as_device_ptr(),
                        blk, q_heads, kv_heads, cap as i32, splits, scale,
                        out[0].as_device_ptr(), out[1].as_device_ptr(), out[2].as_device_ptr(), kv_cap,
                    )
                    .unwrap();
            }
            for i in 0..sizes.len() {
                assert_eq!(
                    download::<u32>(&stream, &got[i], sizes[i]),
                    download::<u32>(&stream, &want[i], sizes[i]),
                    "ring partials differ at ctx_len={end} (part {i})"
                );
            }
        }
    }

    /// Qwen4 DFlash2 geometry (16 query / 2 KV heads, block 8: 2048 warps-worth of threads)
    /// launches as token groups along grid z and matches a CPU softmax reference.
    #[test]
    fn dflash2_attention_supports_wide_gqa_groups() {
        let Some(dev) = crate::test_device() else { return };
        let _ctx = CudaContext::primary(&dev).unwrap();
        let stream = CudaStream::new().unwrap();
        let kernels = Dflash2Kernels::load().unwrap();
        let (blk, q_heads, kv_heads, dim, splits, window, ring) = (8usize, 16usize, 2usize, 128usize, 8usize, 32usize, 32usize);
        let ctx_len = 75usize;
        let kv_dim = kv_heads * dim;
        let sequence = |n: usize, salt: usize| {
            (0..n).map(|i| f32_to_bf16((((i * 37 + salt) % 61) as f32 - 30.0) / 41.0)).collect::<Vec<u16>>()
        };
        let q_bits = sequence(blk * q_heads * dim, 3);
        let k_bits = sequence(ring * kv_dim, 7);
        let v_bits = sequence(ring * kv_dim, 11);
        let bk_bits = sequence(blk * kv_dim, 13);
        let bv_bits = sequence(blk * kv_dim, 19);
        let (q, k, v) = (upload(&stream, &q_bits), upload(&stream, &k_bits), upload(&stream, &v_bits));
        let (bk, bv) = (upload(&stream, &bk_bits), upload(&stream, &bv_bits));
        let mut pos = DeviceBuffer::alloc_managed(4).unwrap();
        unsafe { pos.as_host_slice_mut::<i32>()[0] = ctx_len as i32 };
        let rows = blk * q_heads * splits;
        let (po, pm, pl) = (
            DeviceBuffer::alloc(rows * dim * 4).unwrap(),
            DeviceBuffer::alloc(rows * 4).unwrap(),
            DeviceBuffer::alloc(rows * 4).unwrap(),
        );
        let scale = (dim as f32).powf(-0.5);
        kernels
            .attn_flash_splitk_posptr(
                &stream, q.as_device_ptr(), k.as_device_ptr(), v.as_device_ptr(), bk.as_device_ptr(),
                bv.as_device_ptr(), pos.as_device_ptr(), blk as i32, q_heads as i32, kv_heads as i32,
                window as i32, splits as i32, scale, po.as_device_ptr(), pm.as_device_ptr(), pl.as_device_ptr(),
                ring as i32,
            )
            .unwrap();
        let (po, pm, pl) = (download::<f32>(&stream, &po, rows * dim), download::<f32>(&stream, &pm, rows), download::<f32>(&stream, &pl, rows));
        let f = |b: &[u16], i: usize| bf16_to_f32(b[i]);
        for t in 0..blk {
            for h in 0..q_heads {
                let kvh = h / (q_heads / kv_heads);
                // Keys: the last `window` context positions (ring slots), then the block.
                let keys: Vec<(&[u16], &[u16], usize)> = (ctx_len - window..ctx_len)
                    .map(|p| (k_bits.as_slice(), v_bits.as_slice(), (p % ring) * kv_dim + kvh * dim))
                    .chain((0..blk).map(|b| (bk_bits.as_slice(), bv_bits.as_slice(), b * kv_dim + kvh * dim)))
                    .collect();
                let qo = (t * q_heads + h) * dim;
                let scores: Vec<f32> = keys
                    .iter()
                    .map(|(kb, _, o)| (0..dim).map(|d| f(&q_bits, qo + d) * scale * f(kb, o + d)).sum())
                    .collect();
                let mx = scores.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                let w: Vec<f32> = scores.iter().map(|s| (s - mx).exp()).collect();
                let den: f32 = w.iter().sum();
                // Merge the GPU split partials.
                let base = (t * q_heads + h) * splits;
                let gm = (0..splits).map(|s| pm[base + s]).fold(f32::NEG_INFINITY, f32::max);
                let gl: f32 = (0..splits).map(|s| pl[base + s] * (pm[base + s] - gm).exp()).sum();
                for d in 0..dim {
                    let want: f32 = keys.iter().zip(&w).map(|((_, vb, o), wi)| wi * f(vb, o + d)).sum::<f32>() / den;
                    let got: f32 = (0..splits).map(|s| po[(base + s) * dim + d] * (pm[base + s] - gm).exp()).sum::<f32>() / gl;
                    assert!((got - want).abs() < 2e-3, "t={t} h={h} d={d}: got {got} want {want}");
                }
            }
        }
    }

    #[test]
    fn dflash2_embed_gather_copies_rows() {
        let Some(dev) = crate::test_device() else { return };
        let _ctx = CudaContext::primary(&dev).unwrap();
        let stream = CudaStream::new().unwrap();
        let kernels = Dflash2Kernels::load().unwrap();
        let (vocab, d) = (37usize, 300usize);
        let table: Vec<u16> = (0..vocab * d).map(|i| (i * 7 % 65521) as u16).collect();
        let ids = [5i32, 36, 0, 5];
        let (t, i) = (upload(&stream, &table), upload(&stream, &ids));
        let out = DeviceBuffer::alloc(ids.len() * d * 2).unwrap();
        kernels.embed_gather(&stream, out.as_device_ptr(), t.as_device_ptr(), i.as_device_ptr(), ids.len() as i32, d as i32).unwrap();
        let got = download::<u16>(&stream, &out, ids.len() * d);
        for (r, &id) in ids.iter().enumerate() {
            assert_eq!(&got[r * d..(r + 1) * d], &table[id as usize * d..(id as usize + 1) * d]);
        }
    }

    #[test]
    fn dflash2_nvfp4_quantizer_and_head_match_cpu() {
        const K: usize = 2304;
        const N: usize = 13;
        const M: usize = 7;
        const E2M1: [f32; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];

        fn decode_e4m3(bits: u8) -> f32 {
            let exponent = (bits >> 3) as i32;
            let mantissa = (bits & 7) as f32 / 8.0;
            if exponent == 0 {
                mantissa * 2.0f32.powi(-6)
            } else {
                (1.0 + mantissa) * 2.0f32.powi(exponent - 7)
            }
        }
        fn distance(value: f32, quantized: f32) -> f32 {
            (value - quantized).abs()
        }

        let Some(dev) = crate::test_device() else { return };
        let _ctx = CudaContext::primary(&dev).unwrap();
        let kernels = Dflash2Kernels::load().unwrap();
        let stream = CudaStream::new().unwrap();
        let weight: Vec<_> = (0..N * K)
            .map(|i| {
                let row = i / K;
                let group = (i % K) / 16;
                let value = ((i * 73 % 311) as f32 - 155.0) * 2.0f32.powi(-(group as i32 % 6));
                f32_to_bf16(if row == 0 || group == 9 {
                    0.0
                } else {
                    value / 512.0
                })
            })
            .collect();
        let x: Vec<_> = (0..M * K)
            .map(|i| f32_to_bf16(((i * 143 % 499) as f32 - 249.0) / 443.0))
            .collect();
        let wb = upload(&stream, &weight);
        let xb = upload(&stream, &x);
        let packed = DeviceBuffer::alloc(N * K / 2).unwrap();
        let block = DeviceBuffer::alloc(N * K / 16).unwrap();
        let row = DeviceBuffer::alloc(N * 4).unwrap();
        let out = DeviceBuffer::alloc(M * N * 4).unwrap();
        kernels
            .quantize_bf16_to_nvfp4(
                &stream,
                wb.as_device_ptr(),
                N as i32,
                K as i32,
                packed.as_device_ptr(),
                block.as_device_ptr(),
                row.as_device_ptr(),
            )
            .unwrap();

        let packed_bytes = download::<u8>(&stream, &packed, N * K / 2);
        let block_bytes = download::<u8>(&stream, &block, N * K / 16);
        let row_scales = download::<f32>(&stream, &row, N);
        let mut decoded = vec![0.0; weight.len()];
        for r in 0..N {
            let weights = &weight[r * K..(r + 1) * K];
            let peak = weights
                .iter()
                .map(|&w| bf16_to_f32(w).abs())
                .fold(0.0, f32::max);
            let expected = if peak == 0.0 { 1.0 } else { peak / 2688.0 };
            assert_eq!(row_scales[r], expected);
            let (groups, _) = weights.as_chunks::<16>();
            for (g, group) in groups.iter().enumerate() {
                let want = group
                    .iter()
                    .map(|&w| bf16_to_f32(w).abs() * row_scales[r].recip())
                    .fold(0.0, f32::max)
                    / 6.0;
                let scale = decode_e4m3(block_bytes[r * (K / 16) + g]);
                assert!((0..=126).all(
                    |bits| distance(want, scale) <= distance(want, decode_e4m3(bits)) + 0.00004
                ));
                for (i, &w) in group.iter().enumerate() {
                    let index = r * K + 16 * g + i;
                    let code = (packed_bytes[index / 2] >> (4 * (index % 2))) & 15;
                    let magnitude = E2M1[(code & 7) as usize];
                    let got = if code & 8 == 0 { magnitude } else { -magnitude };
                    let target = if scale == 0.0 {
                        0.0
                    } else {
                        bf16_to_f32(w) * row_scales[r].recip() * scale.recip()
                    };
                    assert!(E2M1.iter().all(|&v| {
                        distance(target, got) <= distance(target, v) + 1e-6
                            && distance(target, got) <= distance(target, -v) + 1e-6
                    }));
                    decoded[index] = got * scale * row_scales[r];
                }
            }
        }

        for m in [1, 5, 7] {
            kernels
                .linear_nvfp4_batched_f32(
                    &stream,
                    xb.as_device_ptr(),
                    packed.as_device_ptr(),
                    block.as_device_ptr(),
                    row.as_device_ptr(),
                    m,
                    K as i32,
                    N as i32,
                    out.as_device_ptr(),
                )
                .unwrap();
            let logits = download::<f32>(&stream, &out, m as usize * N);
            for t in 0..m as usize {
                for r in 0..N {
                    let expected = (0..K)
                        .map(|i| {
                            f64::from(bf16_to_f32(x[t * K + i])) * f64::from(decoded[r * K + i])
                        })
                        .sum::<f64>();
                    let got = f64::from(logits[t * N + r]);
                    assert!(
                        (got - expected).abs() < 2e-5,
                        "m={m} row {r}, token {t}: {got} vs {expected}"
                    );
                }
            }
        }
    }
}
