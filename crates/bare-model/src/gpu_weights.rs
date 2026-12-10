use std::fs::File;
use std::os::unix::fs::FileExt;
use std::sync::atomic::{AtomicUsize, Ordering};

use bare_cuda::fp8_kernels::Fp8DenseKernels;
use bare_cuda::{CudaStream, DeviceBuffer};
use bare_runtime::arena::{UnifiedArena, DEFAULT_ARENA_ALIGN};
use bare_runtime::mem_guard::MemoryGuard;

use crate::config::InklingModelConfig;
use crate::safetensors::{SafetensorsArchive, TensorView};
use crate::weights::{
    AttnNormWeights, ExpertWeights, InklingTextWeights, LayerControllers, SconvWeights,
};

#[derive(Clone, Copy)]
pub enum GpuSconv {
    Static { weight: u64 },
    Dynamic { static_w: u64, weight_proj: u64 },
}

#[derive(Clone, Copy)]
pub enum GpuAttnNorm {
    Shared(u64),
    Split { q: u64, k: u64, v: u64 },
}

#[derive(Clone, Copy)]
pub struct GpuController {
    pub down: u64,
    pub gain: u64,
    pub forget: u64,
}

#[derive(Clone, Copy)]
pub struct GpuLayerControllers {
    pub attn: GpuController,
    pub mlp: GpuController,
    pub k: GpuController,
    pub v: GpuController,
}

#[derive(Clone, Copy)]
pub enum GpuExperts {
    Nvfp4 {
        w13_weight: u64,
        w13_scale: u64,
        w13_amax: u64,
        w13_outer_denom: u64,
        w2_weight: u64,
        w2_scale: u64,
        w2_amax: u64,
        w2_outer_denom: u64,
    },
    Mxfp8 {
        w13_weight: u64,
        w13_scale: u64,
        w2_weight: u64,
        w2_scale: u64,
    },
}

pub struct GpuLayerWeights {
    pub attn_norm: GpuAttnNorm,
    pub attn_sconv: u64,
    pub wq_du: u64,
    pub wk_dv: u64,
    pub wv_dv: u64,
    pub wr_du: u64,
    pub wo_ud: u64,
    pub gate_attn: u64,
    pub attn_sink_proj: u64,
    pub k_sconv: GpuSconv,
    pub v_sconv: GpuSconv,
    pub q_l2_clip: u64,
    pub rel_l2_clip: u64,
    pub rel_logits_proj: u64,
    pub mlp_norm: u64,
    pub mlp_sconv: u64,
    pub gate_weight: u64,
    pub gate_bias: u64,
    pub experts: GpuExperts,
    pub controllers: Option<GpuLayerControllers>,
}

pub struct GpuWeightStore {
    _arena: UnifiedArena,
    _scaled_queries_buf: DeviceBuffer,
    pub load_mode: &'static str,
    pub embed: u64,
    pub embed_norm: u64,
    pub norm: u64,
    pub unembed: u64,
    pub layers: Vec<GpuLayerWeights>,
    pub attn_queries_scaled: Vec<u64>,
    pub mlp_queries_scaled: Vec<u64>,
    pub output_query_scaled: u64,
    pub loop_queries_scaled: Vec<[u64; 4]>,
}

fn decode_f32_view(view: TensorView<'_>) -> Vec<f32> {
    view.data
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&chunk| f32::from_le_bytes(chunk))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decodes_misaligned_f32_safetensors_payload() {
        let path = std::env::temp_dir().join(format!(
            "bare-misaligned-f32-{}.safetensors",
            std::process::id()
        ));
        let mut header = br#"{"bf16":{"dtype":"BF16","shape":[1],"data_offsets":[0,2]},"f32":{"dtype":"F32","shape":[2],"data_offsets":[2,10]}}"#.to_vec();
        header.resize(header.len().next_multiple_of(8), b' ');
        let mut file = (header.len() as u64).to_le_bytes().to_vec();
        file.extend(header);
        file.extend(0x3f80u16.to_le_bytes());
        let expected = [1.25f32, -3.5];
        for value in expected {
            file.extend(value.to_le_bytes());
        }
        std::fs::write(&path, file).unwrap();
        let archive = SafetensorsArchive::open(&path);
        std::fs::remove_file(&path).unwrap();

        let archive = archive.unwrap();
        let view = archive.get("f32").unwrap();
        assert_eq!(view.data.as_ptr().align_offset(4), 2);
        assert_eq!(decode_f32_view(view), expected);
    }
}

fn read_exact_at(file: &File, mut dst: &mut [u8], mut offset: u64) -> Result<(), String> {
    while !dst.is_empty() {
        let n = file
            .read_at(dst, offset)
            .map_err(|e| format!("pread failed at offset {offset}: {e}"))?;
        if n == 0 {
            return Err(format!("unexpected EOF during pread at offset {offset}"));
        }
        dst = &mut dst[n..];
        offset += n as u64;
    }
    Ok(())
}

impl GpuWeightStore {
    pub fn load(
        archive: &SafetensorsArchive,
        weights: &InklingTextWeights<'_>,
        cfg: &InklingModelConfig,
        guard: &MemoryGuard,
        _stream: &CudaStream,
    ) -> Result<Self, String> {
        let cap = weights.total_bytes + weights.tensor_count * DEFAULT_ARENA_ALIGN + 4096;
        let mut arena = UnifiedArena::allocate_device(cap, guard).map_err(|e| e.to_string())?;

        const CHUNK_SIZE: usize = 4 * 1024 * 1024;
        let mut copy_tasks: Vec<(u64, u64, usize)> = Vec::with_capacity(weights.tensor_count * 2);

        let mut plan_view = |view: TensorView<'_>| -> Result<u64, String> {
            let len = view.data.len();
            let slice = arena
                .alloc_aligned(len, DEFAULT_ARENA_ALIGN)
                .map_err(|e| e.to_string())?;
            let src_off = archive.tensor_file_offset(&view);
            let mut cur = 0usize;
            while cur < len {
                let take = (len - cur).min(CHUNK_SIZE);
                copy_tasks.push((src_off + cur as u64, slice.device_ptr + cur as u64, take));
                cur += take;
            }
            Ok(slice.device_ptr)
        };

        let embed = plan_view(weights.embed)?;
        let embed_norm = plan_view(weights.embed_norm)?;
        let norm = plan_view(weights.norm)?;
        let unembed = plan_view(weights.unembed)?;

        let mut layers = Vec::with_capacity(weights.layers.len());
        for l in &weights.layers {
            let attn_norm = match l.attn_norm {
                AttnNormWeights::Shared(w) => GpuAttnNorm::Shared(plan_view(w)?),
                AttnNormWeights::Split { q, k, v } => GpuAttnNorm::Split {
                    q: plan_view(q)?,
                    k: plan_view(k)?,
                    v: plan_view(v)?,
                },
            };
            let k_sconv = match l.k_sconv {
                SconvWeights::Static { weight } => GpuSconv::Static {
                    weight: plan_view(weight)?,
                },
                SconvWeights::Dynamic {
                    static_w,
                    weight_proj,
                } => GpuSconv::Dynamic {
                    static_w: plan_view(static_w)?,
                    weight_proj: plan_view(weight_proj)?,
                },
            };
            let v_sconv = match l.v_sconv {
                SconvWeights::Static { weight } => GpuSconv::Static {
                    weight: plan_view(weight)?,
                },
                SconvWeights::Dynamic {
                    static_w,
                    weight_proj,
                } => GpuSconv::Dynamic {
                    static_w: plan_view(static_w)?,
                    weight_proj: plan_view(weight_proj)?,
                },
            };
            let experts = match l.experts {
                ExpertWeights::Nvfp4 {
                    w13_weight,
                    w13_scale,
                    w13_amax,
                    w13_outer_scale_denom,
                    w2_weight,
                    w2_scale,
                    w2_amax,
                    w2_outer_scale_denom,
                } => GpuExperts::Nvfp4 {
                    w13_weight: plan_view(w13_weight)?,
                    w13_scale: plan_view(w13_scale)?,
                    w13_amax: plan_view(w13_amax)?,
                    w13_outer_denom: plan_view(w13_outer_scale_denom)?,
                    w2_weight: plan_view(w2_weight)?,
                    w2_scale: plan_view(w2_scale)?,
                    w2_amax: plan_view(w2_amax)?,
                    w2_outer_denom: plan_view(w2_outer_scale_denom)?,
                },
                ExpertWeights::Mxfp8 {
                    w13_weight,
                    w13_scale,
                    w2_weight,
                    w2_scale,
                } => GpuExperts::Mxfp8 {
                    w13_weight: plan_view(w13_weight)?,
                    w13_scale: plan_view(w13_scale)?,
                    w2_weight: plan_view(w2_weight)?,
                    w2_scale: plan_view(w2_scale)?,
                },
            };
            let controllers = if let Some(LayerControllers {
                attn,
                mlp,
                k,
                v,
            }) = l.controllers
            {
                Some(GpuLayerControllers {
                    attn: GpuController {
                        down: plan_view(attn.down_weight)?,
                        gain: plan_view(attn.gain_weight)?,
                        forget: plan_view(attn.forget_weight)?,
                    },
                    mlp: GpuController {
                        down: plan_view(mlp.down_weight)?,
                        gain: plan_view(mlp.gain_weight)?,
                        forget: plan_view(mlp.forget_weight)?,
                    },
                    k: GpuController {
                        down: plan_view(k.down_weight)?,
                        gain: plan_view(k.gain_weight)?,
                        forget: plan_view(k.forget_weight)?,
                    },
                    v: GpuController {
                        down: plan_view(v.down_weight)?,
                        gain: plan_view(v.gain_weight)?,
                        forget: plan_view(v.forget_weight)?,
                    },
                })
            } else {
                None
            };

            layers.push(GpuLayerWeights {
                attn_norm,
                attn_sconv: plan_view(l.attn_sconv)?,
                wq_du: plan_view(l.wq_du)?,
                wk_dv: plan_view(l.wk_dv)?,
                wv_dv: plan_view(l.wv_dv)?,
                wr_du: plan_view(l.wr_du)?,
                wo_ud: plan_view(l.wo_ud)?,
                gate_attn: plan_view(l.gate_attn)?,
                attn_sink_proj: plan_view(l.attn_sink_proj)?,
                k_sconv,
                v_sconv,
                q_l2_clip: plan_view(l.q_l2_clip)?,
                rel_l2_clip: plan_view(l.rel_l2_clip)?,
                rel_logits_proj: plan_view(l.rel_logits_proj)?,
                mlp_norm: plan_view(l.mlp_norm)?,
                mlp_sconv: plan_view(l.mlp_sconv)?,
                gate_weight: plan_view(l.gate_weight)?,
                gate_bias: match l.gate_bias {
                    Some(b) => plan_view(b)?,
                    None => 0,
                },
                experts,
                controllers,
            });
        }

        // Execute parallel pread across 8 worker threads
        let file_path = archive.file_path();
        let ctx = bare_cuda::current_context_raw().map_err(|e| e.to_string())? as usize;
        let next_task = AtomicUsize::new(0);
        let n_threads = 8usize;
        let results: Vec<Result<(), String>> = std::thread::scope(|s| {
            let mut handles = Vec::with_capacity(n_threads);
            for _ in 0..n_threads {
                handles.push(s.spawn(|| -> Result<(), String> {
                    let f = File::open(file_path)
                        .map_err(|e| format!("failed to open {}: {e}", file_path.display()))?;
                    // SAFETY: `ctx` is the caller's current context, which outlives this
                    // scoped thread.
                    unsafe { bare_cuda::set_current_context_raw(ctx as *mut _) }.map_err(|e| e.to_string())?;
                    let mut stage: Vec<u8> = Vec::with_capacity(1024 * 1024);
                    loop {
                        let idx = next_task.fetch_add(1, Ordering::Relaxed);
                        if idx >= copy_tasks.len() {
                            break;
                        }
                        let (src_off, dst_ptr, len) = copy_tasks[idx];
                        stage.resize(len, 0);
                        read_exact_at(&f, &mut stage, src_off)?;
                        bare_cuda::copy_to_device_sync(dst_ptr, &stage)
                            .map_err(|e| e.to_string())?;
                    }
                    Ok(())
                }));
            }
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        });
        for r in results {
            r?;
        }

        // Pre-scale attn_res and loop queries in F32 by H^-0.5
        let h = cfg.text_config.hidden_size;
        let inv_sqrt_h = (h as f32).powf(-0.5);
        let core_len = cfg.text_config.loop_config.core_end - cfg.text_config.loop_config.core_start;

        let total_attn_q_elems: usize = weights.attn_res.attn_queries.iter().map(|q| q.numel()).sum();
        let total_mlp_q_elems: usize = weights.attn_res.mlp_queries.iter().map(|q| q.numel()).sum();
        let total_out_q_elems = weights.attn_res.output_query.numel();
        let total_loop_q_elems = core_len * 4 * h;
        let total_q_floats =
            total_attn_q_elems + total_mlp_q_elems + total_out_q_elems + total_loop_q_elems;

        let mut scaled_queries_buf =
            DeviceBuffer::alloc_managed(total_q_floats * std::mem::size_of::<f32>())
                .map_err(|e| e.to_string())?;
        let base_ptr = scaled_queries_buf.as_device_ptr();
        let dst = unsafe { scaled_queries_buf.as_host_slice_mut::<f32>() };
        let mut cursor = 0usize;

        let mut push_scaled = |src: &[f32]| -> u64 {
            let ptr = base_ptr + (cursor * 4) as u64;
            for &v in src {
                dst[cursor] = v * inv_sqrt_h;
                cursor += 1;
            }
            ptr
        };

        let mut attn_queries_scaled = Vec::with_capacity(weights.attn_res.attn_queries.len());
        for q in &weights.attn_res.attn_queries {
            attn_queries_scaled.push(push_scaled(&decode_f32_view(*q)));
        }
        let mut mlp_queries_scaled = Vec::with_capacity(weights.attn_res.mlp_queries.len());
        for q in &weights.attn_res.mlp_queries {
            mlp_queries_scaled.push(push_scaled(&decode_f32_view(*q)));
        }
        let output_query_scaled = push_scaled(&decode_f32_view(weights.attn_res.output_query));

        let loop_q = decode_f32_view(weights.middle_cycle_cross_pass_queries);
        let loop_kv_q = decode_f32_view(weights.middle_cycle_cross_pass_kv_queries);
        let mut loop_queries_scaled = Vec::with_capacity(core_len);
        for c in 0..core_len {
            let p_attn = push_scaled(&loop_q[(2 * c) * h..(2 * c + 1) * h]);
            let p_k = push_scaled(&loop_kv_q[(2 * c) * h..(2 * c + 1) * h]);
            let p_v = push_scaled(&loop_kv_q[(2 * c + 1) * h..(2 * c + 2) * h]);
            let p_mlp = push_scaled(&loop_q[(2 * c + 1) * h..(2 * c + 2) * h]);
            loop_queries_scaled.push([p_attn, p_k, p_v, p_mlp]);
        }

        Ok(Self {
            _arena: arena,
            _scaled_queries_buf: scaled_queries_buf,
            load_mode: "parallel_pread",
            embed,
            embed_norm,
            norm,
            unembed,
            layers,
            attn_queries_scaled,
            mlp_queries_scaled,
            output_query_scaled,
            loop_queries_scaled,
        })
    }
}

#[derive(Clone, Copy)]
pub struct GpuFp8Mat {
    pub weight: u64,
    pub scale: u64,
}

pub struct GpuFp8PassControllers {
    pub attn_down: GpuFp8Mat,
    pub k_down: GpuFp8Mat,
    pub v_down: GpuFp8Mat,
    pub mlp_down: GpuFp8Mat,
}

pub struct GpuFp8LayerDense {
    pub wq_du: GpuFp8Mat,
    pub wk_dv: GpuFp8Mat,
    pub wv_dv: GpuFp8Mat,
    pub wr_du: GpuFp8Mat,
    pub gate_attn: GpuFp8Mat,
    pub attn_sink_proj: GpuFp8Mat,
    pub wo_ud: GpuFp8Mat,
    pub k_sconv_dyn: Option<GpuFp8Mat>,
    pub v_sconv_dyn: Option<GpuFp8Mat>,
    pub controllers: Option<GpuFp8PassControllers>,
}

pub struct GpuFp8DenseStore {
    _arena: UnifiedArena,
    pub unembed: GpuFp8Mat,
    pub layers: Vec<GpuFp8LayerDense>,
}

impl GpuFp8DenseStore {
    pub fn quantize_from(
        weights: &GpuWeightStore,
        cfg: &InklingModelConfig,
        fp8k: &Fp8DenseKernels,
        guard: &MemoryGuard,
        stream: &CudaStream,
    ) -> Result<Self, String> {
        let tc = &cfg.text_config;
        let h = tc.hidden_size;
        let q_dim = tc.num_attention_heads * tc.head_dim;
        let kv_dim = tc.num_key_value_heads * tc.head_dim;
        let r_dim = tc.num_attention_heads * tc.d_rel;
        let dyn_rows = tc.num_key_value_heads * tc.sconv_kernel_size;
        let ctrl_rank = tc.loop_config.gate_rank;

        let per_layer_elems =
            (q_dim + kv_dim + kv_dim + r_dim + q_dim + tc.num_attention_heads + 2 * dyn_rows) * h
                + h * q_dim;
        let per_layer_rows =
            q_dim + kv_dim + kv_dim + r_dim + q_dim + tc.num_attention_heads + 2 * dyn_rows + h;
        let n_ctrl_layers = weights.layers.iter().filter(|l| l.controllers.is_some()).count();
        let ctrl_bytes =
            n_ctrl_layers * 4 * (ctrl_rank * 2 * h + ctrl_rank * 4 + 2 * DEFAULT_ARENA_ALIGN);
        let total_bytes = tc.vocab_size * h
            + tc.vocab_size * 4
            + weights.layers.len() * (per_layer_elems + per_layer_rows * 4)
            + ctrl_bytes
            + 512 * DEFAULT_ARENA_ALIGN;

        let mut arena =
            UnifiedArena::allocate_device(total_bytes, guard).map_err(|e| e.to_string())?;

        let mut q_mat = |src_bf16: u64, n: usize, k: usize| -> Result<GpuFp8Mat, String> {
            let w = arena
                .alloc_aligned((n * k).max(16), DEFAULT_ARENA_ALIGN)
                .map_err(|e| e.to_string())?;
            let s = arena
                .alloc_aligned((n * 4).max(16), DEFAULT_ARENA_ALIGN)
                .map_err(|e| e.to_string())?;
            fp8k.quantize_bf16_to_fp8_rowwise(
                stream,
                src_bf16,
                n as i32,
                k as i32,
                w.device_ptr,
                s.device_ptr,
            )
            .map_err(|e| e.to_string())?;
            Ok(GpuFp8Mat {
                weight: w.device_ptr,
                scale: s.device_ptr,
            })
        };

        let unembed = q_mat(weights.unembed, tc.vocab_size, h)?;
        let mut layers = Vec::with_capacity(weights.layers.len());
        for l in &weights.layers {
            let k_sconv_dyn = match l.k_sconv {
                GpuSconv::Dynamic { weight_proj, .. } => Some(q_mat(weight_proj, dyn_rows, h)?),
                GpuSconv::Static { .. } => None,
            };
            let v_sconv_dyn = match l.v_sconv {
                GpuSconv::Dynamic { weight_proj, .. } => Some(q_mat(weight_proj, dyn_rows, h)?),
                GpuSconv::Static { .. } => None,
            };
            let controllers = match l.controllers.as_ref() {
                Some(c) => Some(GpuFp8PassControllers {
                    attn_down: q_mat(c.attn.down, ctrl_rank, 2 * h)?,
                    k_down: q_mat(c.k.down, ctrl_rank, 2 * h)?,
                    v_down: q_mat(c.v.down, ctrl_rank, 2 * h)?,
                    mlp_down: q_mat(c.mlp.down, ctrl_rank, 2 * h)?,
                }),
                None => None,
            };
            layers.push(GpuFp8LayerDense {
                wq_du: q_mat(l.wq_du, q_dim, h)?,
                wk_dv: q_mat(l.wk_dv, kv_dim, h)?,
                wv_dv: q_mat(l.wv_dv, kv_dim, h)?,
                wr_du: q_mat(l.wr_du, r_dim, h)?,
                gate_attn: q_mat(l.gate_attn, q_dim, h)?,
                attn_sink_proj: q_mat(l.attn_sink_proj, tc.num_attention_heads, h)?,
                wo_ud: q_mat(l.wo_ud, h, q_dim)?,
                k_sconv_dyn,
                v_sconv_dyn,
                controllers,
            });
        }
        stream.synchronize().map_err(|e| e.to_string())?;

        Ok(Self {
            _arena: arena,
            unembed,
            layers,
        })
    }

    /// Re-quantizes every matrix in place from the (modified) BF16 `weights`, e.g. after a
    /// statically merged LoRA: the result equals `quantize_from` of the merged weights.
    pub fn requantize_from(
        &self,
        weights: &GpuWeightStore,
        cfg: &InklingModelConfig,
        fp8k: &Fp8DenseKernels,
        stream: &CudaStream,
    ) -> Result<(), String> {
        let tc = &cfg.text_config;
        let h = tc.hidden_size;
        let q_dim = tc.num_attention_heads * tc.head_dim;
        let kv_dim = tc.num_key_value_heads * tc.head_dim;
        let r_dim = tc.num_attention_heads * tc.d_rel;
        let dyn_rows = tc.num_key_value_heads * tc.sconv_kernel_size;
        let ctrl_rank = tc.loop_config.gate_rank;
        let q = |src_bf16: u64, dst: &GpuFp8Mat, n: usize, k: usize| -> Result<(), String> {
            fp8k.quantize_bf16_to_fp8_rowwise(stream, src_bf16, n as i32, k as i32, dst.weight, dst.scale)
                .map_err(|e| e.to_string())
        };
        q(weights.unembed, &self.unembed, tc.vocab_size, h)?;
        for (l, f) in weights.layers.iter().zip(&self.layers) {
            q(l.wq_du, &f.wq_du, q_dim, h)?;
            q(l.wk_dv, &f.wk_dv, kv_dim, h)?;
            q(l.wv_dv, &f.wv_dv, kv_dim, h)?;
            q(l.wr_du, &f.wr_du, r_dim, h)?;
            q(l.gate_attn, &f.gate_attn, q_dim, h)?;
            q(l.attn_sink_proj, &f.attn_sink_proj, tc.num_attention_heads, h)?;
            q(l.wo_ud, &f.wo_ud, h, q_dim)?;
            if let (GpuSconv::Dynamic { weight_proj, .. }, Some(m)) = (l.k_sconv, &f.k_sconv_dyn) {
                q(weight_proj, m, dyn_rows, h)?;
            }
            if let (GpuSconv::Dynamic { weight_proj, .. }, Some(m)) = (l.v_sconv, &f.v_sconv_dyn) {
                q(weight_proj, m, dyn_rows, h)?;
            }
            if let (Some(c), Some(fc)) = (l.controllers.as_ref(), f.controllers.as_ref()) {
                q(c.attn.down, &fc.attn_down, ctrl_rank, 2 * h)?;
                q(c.k.down, &fc.k_down, ctrl_rank, 2 * h)?;
                q(c.v.down, &fc.v_down, ctrl_rank, 2 * h)?;
                q(c.mlp.down, &fc.mlp_down, ctrl_rank, 2 * h)?;
            }
        }
        stream.synchronize().map_err(|e| e.to_string())
    }
}
