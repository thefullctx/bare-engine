//! Streaming Qwen4-35B-A3B weight loader, NVFP4 expert repacker and `--fp8-dense`
//! rowwise converter.
//!
//! The 47 GB checkpoint is **never** mmap'd as a whole: the shard headers are read with
//! `pread`, and the tensor payloads are streamed through per-worker 64 MiB staging
//! buffers straight into preallocated `DeviceBuffer`s. Each finished shard is dropped
//! from the OS page cache with `POSIX_FADV_DONTNEED`, so a GB10's unified LPDDR5X is
//! not charged twice for the weights.
//!
//! `embed_tokens` always stays BF16 (the drafter and the 4-stream input gather raw BF16
//! rows). With `fp8_dense`, every eligible large dense matrix is quantised on the worker
//! threads before upload, so no dead BF16 GPU matrix is ever allocated alongside it.

use std::collections::{BTreeMap, HashMap, VecDeque};
use std::fs::File;
use std::os::unix::fs::FileExt;
use std::os::unix::io::AsRawFd;
use std::path::{Path, PathBuf};
use std::sync::{mpsc, Arc, Mutex};
use std::time::Instant;

use bare_cuda::{copy_to_device_sync, CudaContext, DeviceBuffer};
use bare_runtime::mem_guard::MemoryGuard;
use serde_json::Value;

use crate::qwen4_config::{Qwen4Config, Qwen4LayerKind, MTP_PREFIX, TEXT_PREFIX, VISION_PREFIX};
use crate::safetensors::{DType, TensorMeta};

/// Per-worker staging size. Payloads are copied in 64 MiB chunks.
pub const STREAM_CHUNK_BYTES: usize = 64 << 20;
/// Parallel `pread` workers per shard.
pub const DEFAULT_STREAM_WORKERS: usize = 8;

/// Storage format of a dense weight matrix on the GPU.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DenseFormat {
    Bf16,
    Fp8Rowwise,
}

/// BF16 or rowwise-FP8 dense matrix, matching the Wave 2 `Qwen4Kernels` contract.
pub struct DenseMatrix {
    weights: DeviceBuffer,
    scales: Option<DeviceBuffer>,
    rows: usize,
    cols: usize,
}

impl DenseMatrix {
    pub fn format(&self) -> DenseFormat {
        if self.scales.is_some() {
            DenseFormat::Fp8Rowwise
        } else {
            DenseFormat::Bf16
        }
    }

    /// Device pointer to the `[rows, cols]` weight array (BF16 or F8_E4M3).
    pub fn weight_ptr(&self) -> u64 {
        self.weights.as_device_ptr()
    }

    /// Device pointer to the `[rows]` F32 rowwise scales, when FP8.
    pub fn scale_ptr(&self) -> Option<u64> {
        self.scales.as_ref().map(|s| s.as_device_ptr())
    }

    pub fn shape(&self) -> (usize, usize) {
        (self.rows, self.cols)
    }

    pub fn gpu_bytes(&self) -> u64 {
        self.weights.len_bytes() as u64
            + self.scales.as_ref().map_or(0, |s| s.len_bytes() as u64)
    }
}

/// One gated hyper-connection mixer (global final mixer or per-layer attn/mlp).
pub struct Qwen4HcWeights {
    pub hc_norm_bf16: DeviceBuffer,
    pub mix_down_bf16: DeviceBuffer,
    pub mix_up_bf16: DeviceBuffer,
    /// Per-layer inject projection; absent from the global final mixer.
    pub block_inject_bf16: Option<DeviceBuffer>,
}

/// Attention stage weights for a `linear_attention` or `full_attention` layer.
pub enum Qwen4StageWeights {
    Linear {
        in_proj_qkv: DenseMatrix,
        in_proj_z: DenseMatrix,
        in_proj_a_bf16: DeviceBuffer,
        in_proj_b_bf16: DeviceBuffer,
        conv1d_bf16: DeviceBuffer,
        a_log_bf16: DeviceBuffer,
        dt_bias_bf16: DeviceBuffer,
        norm_bf16: DeviceBuffer,
        out_proj: DenseMatrix,
    },
    FullQsa {
        q_proj: DenseMatrix,
        k_proj: DenseMatrix,
        v_proj: DenseMatrix,
        o_proj: DenseMatrix,
        q_norm_bf16: DeviceBuffer,
        k_norm_bf16: DeviceBuffer,
        index_qk_proj_bf16: DeviceBuffer,
        index_q_norm_bf16: DeviceBuffer,
        index_k_norm_bf16: DeviceBuffer,
    },
}

/// Parallel lookup embedding: many small FP8 tables plus a device pointer table.
pub struct Qwen4PleWeights {
    pub shards_fp8: Vec<DeviceBuffer>,
    /// `[split_ngram_parts]` U64 device pointers to `shards_fp8`.
    pub d_shard_ptrs: DeviceBuffer,
    pub shard_rows: usize,
    pub weight_scale: f32,
    pub heads_offsets_i64: DeviceBuffer,
    pub heads_offsets_host: [i64; 16],
    pub heads_vocab_sizes_i64: DeviceBuffer,
    pub heads_vocab_sizes_host: [i64; 16],
    pub layer_multipliers_i64: DeviceBuffer,
    pub layer_multipliers_host: [i64; 3],
    pub key_proj: DenseMatrix,
    pub value_proj: DenseMatrix,
    pub norm_key_bf16: DeviceBuffer,
    pub norm_query_bf16: DeviceBuffer,
    pub norm_conv_bf16: DeviceBuffer,
    pub conv1d_bf16: DeviceBuffer,
}

/// Router, shared expert and repacked contiguous NVFP4 routed experts.
pub struct Qwen4MoeWeights {
    pub router_gate_bf16: DeviceBuffer,
    pub shared_gate: DenseMatrix,
    pub shared_up: DenseMatrix,
    pub shared_down: DenseMatrix,
    pub shared_expert_gate_bf16: DeviceBuffer,
    /// `[E, 2 * inter, hidden / 2]` U8 `[gate; up]`.
    pub w13_packed: DeviceBuffer,
    /// `[E, 2 * inter, hidden / 16]` F8_E4M3 block scales.
    pub w13_scale: DeviceBuffer,
    /// `[E, 2]` F32 `[gate, up]`.
    pub w13_scale2: DeviceBuffer,
    /// `[E, 2]` F32 `[gate, up]`.
    pub w13_input_scale: DeviceBuffer,
    /// `[E, hidden, inter / 2]` U8.
    pub w2_packed: DeviceBuffer,
    /// `[E, hidden, inter / 16]` F8_E4M3.
    pub w2_scale: DeviceBuffer,
    /// `[E]` F32.
    pub w2_scale2: DeviceBuffer,
    /// `[E]` F32.
    pub w2_input_scale: DeviceBuffer,
}

/// All GPU weights of one Qwen4 layer.
pub struct Qwen4LayerWeights {
    pub attn_hc: Qwen4HcWeights,
    pub mlp_hc: Qwen4HcWeights,
    pub stage: Qwen4StageWeights,
    pub ple: Option<Qwen4PleWeights>,
    pub moe: Qwen4MoeWeights,
}

/// Timing and byte counters from one streaming upload.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Qwen4UploadStats {
    pub tensors: usize,
    pub bytes_read: u64,
    pub gpu_bytes: u64,
    pub fp8_tensors: usize,
    pub shards: usize,
    pub elapsed_ms: u64,
}

/// Complete GPU weight set for a Qwen4 checkpoint.
pub struct Qwen4Weights {
    pub config: Qwen4Config,
    pub embed_tokens_bf16: DeviceBuffer,
    pub final_hc: Qwen4HcWeights,
    pub lm_head: DenseMatrix,
    pub layers: Vec<Qwen4LayerWeights>,
    pub fp8_dense: bool,
    pub stats: Qwen4UploadStats,
}

impl Qwen4Weights {
    /// Streams a Qwen4 checkpoint into GPU buffers. No full-checkpoint mmap, no dead
    /// BF16 copy for `--fp8-dense`, and `model.visual.*` / `mtp.*` are never read.
    pub fn from_dir(
        dir: impl AsRef<Path>,
        ctx: &CudaContext,
        guard: &MemoryGuard,
        fp8_dense: bool,
    ) -> Result<Self, String> {
        Self::from_dir_with_workers(dir, ctx, guard, fp8_dense, DEFAULT_STREAM_WORKERS)
    }

    pub fn from_dir_with_workers(
        dir: impl AsRef<Path>,
        ctx: &CudaContext,
        guard: &MemoryGuard,
        fp8_dense: bool,
        workers: usize,
    ) -> Result<Self, String> {
        let t0 = Instant::now();
        let dir = dir.as_ref();
        let cfg = Qwen4Config::from_dir(dir)?;
        let index = ShardIndex::open(dir)?;
        let mut builder = LayoutBuilder::default();
        let mut tasks = Vec::new();
        let host = HostValues::default();
        let layout = build_layout(&cfg, &index, &mut builder, &mut tasks, fp8_dense)?;
        let host = Arc::new(Mutex::new(host));
        let gpu_bytes = builder.total_bytes() as u64;
        guard
            .check_headroom(gpu_bytes)
            .map_err(|e| format!("Qwen4 GPU weight budget: {e}"))?;

        let mut arena: Vec<Option<DeviceBuffer>> = builder
            .sizes
            .iter()
            .map(|&bytes| DeviceBuffer::alloc(bytes).map(Some).map_err(|e| e.to_string()))
            .collect::<Result<_, _>>()?;

        let workers = workers.clamp(1, 32);
        let mut bytes_read = 0u64;
        let mut fp8_tensors = 0usize;
        for (shard, shard_meta) in index.shards.iter().enumerate() {
            let shard_tasks: Vec<usize> = tasks
                .iter()
                .enumerate()
                .filter(|(_, t)| t.shard == shard)
                .map(|(i, _)| i)
                .collect();
            if shard_tasks.is_empty() {
                continue;
            }
            let queue = Arc::new(Mutex::new(VecDeque::from(shard_tasks)));
            let (tx, rx) = mpsc::channel::<Result<(usize, usize), String>>();
            std::thread::scope(|scope| {
                let arena = &arena;
                for _ in 0..workers {
                    let queue = Arc::clone(&queue);
                    let tx = tx.clone();
                    let host = Arc::clone(&host);
                    let tasks = &tasks;
                    let shard = shard_meta;
                    scope.spawn(move || {
                        // The driver context is per-thread; bind the primary context
                        // before any blocking HtoD copy on this worker.
                        if let Err(e) = unsafe { bare_cuda::set_current_context_raw(ctx.raw()) } {
                            let _ = tx.send(Err(e.to_string()));
                            return;
                        }
                        let mut stage = vec![0u8; STREAM_CHUNK_BYTES];
                        let mut fp8_stage = Vec::new();
                        let mut scale_stage = Vec::new();
                        loop {
                            let task_id = queue.lock().unwrap().pop_front();
                            let Some(task_id) = task_id else { break };
                            let task = &tasks[task_id];
                            let file = match File::open(&shard.path) {
                                Ok(f) => f,
                                Err(e) => {
                                    let _ = tx.send(Err(format!("{}: {e}", shard.path.display())));
                                    break;
                                }
                            };
                            let result = match task.dest {
                                Dest::Raw { buf, offset } => copy_raw(
                                    &file,
                                    task.file_offset,
                                    task.len,
                                    arena[buf].as_ref().unwrap().as_device_ptr() + offset as u64,
                                    &mut stage,
                                ),
                                Dest::Fp8 { wbuf, sbuf, offset, rows, cols } => copy_fp8(
                                    &file,
                                    task.file_offset,
                                    rows,
                                    cols,
                                    arena[wbuf].as_ref().unwrap().as_device_ptr() + offset as u64,
                                    arena[sbuf].as_ref().unwrap().as_device_ptr(),
                                    &mut stage,
                                    &mut fp8_stage,
                                    &mut scale_stage,
                                ),
                                Dest::Host { slot } => {
                                    let mut bytes = vec![0u8; task.len];
                                    read_exact_at(&file, &mut bytes, task.file_offset).map(|()| {
                                        let mut values = host.lock().unwrap();
                                        let old = match slot {
                                            HostSlot::PleScale(layer) => {
                                                values.ple_scale.insert(layer, bytes)
                                            }
                                            HostSlot::PleOffsets(layer) => {
                                                values.ple_offsets.insert(layer, bytes)
                                            }
                                            HostSlot::PleVocabs(layer) => {
                                                values.ple_vocabs.insert(layer, bytes)
                                            }
                                            HostSlot::PleMultipliers(layer) => {
                                                values.ple_multipliers.insert(layer, bytes)
                                            }
                                        };
                                        let _ = old;
                                    })
                                }
                            };
                            match result {
                                Ok(()) => {
                                    let converted = usize::from(matches!(task.dest, Dest::Fp8 { .. }));
                                    let _ = tx.send(Ok((task.len, converted)));
                                }
                                Err(e) => {
                                    let _ = tx.send(Err(format!("{}: {e}", task.name)));
                                    break;
                                }
                            }
                        }
                    });
                }
                drop(tx);
                for result in rx {
                    let (len, converted) = result?;
                    bytes_read += len as u64;
                    fp8_tensors += converted;
                }
                Ok::<(), String>(())
            })?;
            // Release this shard's pages; the next shard must not double-charge LPDDR5X.
            if let Ok(file) = File::open(&shard_meta.path) {
                unsafe {
                    libc::posix_fadvise(file.as_raw_fd(), 0, 0, libc::POSIX_FADV_DONTNEED);
                }
            }
        }
        ctx.synchronize().map_err(|e| e.to_string())?;

        let host = Arc::try_unwrap(host)
            .map_err(|_| String::from("worker thread retained PLE host staging"))?
            .into_inner()
            .map_err(|_| String::from("PLE host staging mutex poisoned"))?;
        let mut weights = build_weights(&cfg, &layout, &mut arena, host, fp8_dense)?;
        weights.stats = Qwen4UploadStats {
            tensors: tasks.len(),
            bytes_read,
            gpu_bytes,
            fp8_tensors,
            shards: index.shards.len(),
            elapsed_ms: t0.elapsed().as_millis() as u64,
        };
        Ok(weights)
    }

    /// Sum of every GPU buffer (weights, scales and PLE pointer tables).
    pub fn total_gpu_bytes(&self) -> u64 {
        self.stats.gpu_bytes
    }
}

fn read_exact_at(file: &File, buf: &mut [u8], offset: u64) -> Result<(), String> {
    file.read_exact_at(buf, offset)
        .map_err(|e| format!("pread at {offset}: {e}"))
}

fn copy_raw(
    file: &File,
    file_offset: u64,
    len: usize,
    dst: u64,
    stage: &mut [u8],
) -> Result<(), String> {
    let mut done = 0usize;
    while done < len {
        let n = (len - done).min(stage.len());
        read_exact_at(file, &mut stage[..n], file_offset + done as u64)?;
        copy_to_device_sync(dst + done as u64, &stage[..n]).map_err(|e| e.to_string())?;
        done += n;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn copy_fp8(
    file: &File,
    file_offset: u64,
    rows: usize,
    cols: usize,
    w_dst: u64,
    s_dst: u64,
    stage: &mut [u8],
    fp8_stage: &mut Vec<u8>,
    scale_stage: &mut Vec<f32>,
) -> Result<(), String> {
    let row_bytes = cols * 2;
    let rows_per_chunk = (stage.len() / row_bytes).max(1);
    fp8_stage.resize(rows_per_chunk * cols, 0);
    scale_stage.resize(rows_per_chunk, 0.0);
    let mut row = 0usize;
    while row < rows {
        let r = (rows - row).min(rows_per_chunk);
        let bytes = r * row_bytes;
        read_exact_at(file, &mut stage[..bytes], file_offset + row as u64 * row_bytes as u64)?;
        for i in 0..r {
            let (scale, codes) = quantize_row(&stage[i * row_bytes..(i + 1) * row_bytes], cols);
            scale_stage[i] = scale;
            fp8_stage[i * cols..(i + 1) * cols].copy_from_slice(&codes);
        }
        copy_to_device_sync(w_dst + row as u64 * cols as u64, &fp8_stage[..r * cols])
            .map_err(|e| e.to_string())?;
        copy_to_device_sync(s_dst + row as u64 * 4, bytemuck_f32(&scale_stage[..r]))
            .map_err(|e| e.to_string())?;
        row += r;
    }
    Ok(())
}

fn bytemuck_f32(values: &[f32]) -> &[u8] {
    // SAFETY: f32 has no invalid bit patterns and is `Copy`; the slice is only read.
    unsafe { std::slice::from_raw_parts(values.as_ptr() as *const u8, values.len() * 4) }
}

/// Rowwise E4M3 quantiser matching `fp8_dense.cu`: `scale = amax / 448`, zero rows use
/// scale 1, and values are rounded to nearest-even finite E4M3.
fn quantize_row(bf16: &[u8], cols: usize) -> (f32, Vec<u8>) {
    let mut amax = 0f32;
    let mut values = Vec::with_capacity(cols);
    for pair in bf16.as_chunks::<2>().0.iter().take(cols) {
        let bits = u16::from_le_bytes([pair[0], pair[1]]) as u32;
        let v = f32::from_bits(bits << 16);
        amax = amax.max(v.abs());
        values.push(v);
    }
    let scale = if amax > 0.0 { amax / 448.0 } else { 1.0 };
    let inv = if amax > 0.0 { 448.0 / amax } else { 0.0 };
    let codes: Vec<u8> = values
        .iter()
        .map(|&v| e4m3_rne((v * inv).clamp(-448.0, 448.0)))
        .collect();
    (scale, codes)
}

/// RNE quantisation to finite E4M3 (codes 0x00..=0x7E, no Inf/NaN).
fn e4m3_rne(x: f32) -> u8 {
    let sign = if x.is_sign_negative() { 0x80u8 } else { 0u8 };
    let a = x.abs();
    if !a.is_finite() || a == 0.0 {
        return sign;
    }
    let bits = a.to_bits();
    let exp = ((bits >> 23) & 0xff) as i32;
    let frac = bits & 0x7f_ffff;
    if exp == 0 {
        // Subnormal f32: far below the smallest E4M3 subnormal (2^-9).
        return sign;
    }
    let e = exp - 127;
    if e < -6 {
        // E4M3 subnormals are m * 2^-9 for m = 0..7.
        let scaled = a * 512.0;
        let m = round_even(scaled);
        return sign | m.min(7) as u8;
    }
    // The implicit bit makes the mantissa 24 bits: keep the top 3 after it.
    // The leading 1 is implicit: the 3 stored mantissa bits are the top 3 of the
    // 23-bit f32 fraction. The implicit bit stays out of the round-to-even decision.
    let mut m = frac >> 20;
    let rem = frac & 0xf_ffff;
    if rem > 0x8_0000 || (rem == 0x8_0000 && m & 1 == 1) {
        m += 1;
    }
    let mut encoded_e = e + 7;
    if m == 8 {
        m = 0;
        encoded_e += 1;
    }
    if encoded_e > 15 || (encoded_e == 15 && m > 6) {
        return sign | 0x7e; // saturate to 448
    }
    sign | ((encoded_e as u8) << 3) | m as u8
}

fn round_even(x: f32) -> u32 {
    let f = x.floor();
    let frac = x - f;
    let lo = f as u32;
    if frac > 0.5 || (frac == 0.5 && lo % 2 == 1) {
        lo + 1
    } else {
        lo
    }
}

// ---------------------------------------------------------------------------------------
// Shard headers (pread only; no archive-wide mmap)
// ---------------------------------------------------------------------------------------

struct Shard {
    path: PathBuf,
    data_start: u64,
    tensors: HashMap<String, TensorMeta>,
}

struct ShardIndex {
    shards: Vec<Shard>,
    weight_map: BTreeMap<String, String>,
}

impl ShardIndex {
    fn open(dir: &Path) -> Result<Self, String> {
        let index_path = dir.join("model.safetensors.index.json");
        let text = std::fs::read_to_string(&index_path)
            .map_err(|e| format!("{}: {e}", index_path.display()))?;
        let value: Value =
            serde_json::from_str(&text).map_err(|e| format!("{}: {e}", index_path.display()))?;
        let weight_map: BTreeMap<String, String> = value
            .get("weight_map")
            .and_then(Value::as_object)
            .ok_or_else(|| String::from("model.safetensors.index.json has no weight_map"))?
            .iter()
            .map(|(k, v)| {
                v.as_str()
                    .map(|s| (k.clone(), s.to_string()))
                    .ok_or_else(|| format!("invalid shard name for {k}"))
            })
            .collect::<Result<_, _>>()?;
        let mut names: Vec<&String> = weight_map.values().collect();
        names.sort();
        names.dedup();
        let mut shards = Vec::with_capacity(names.len());
        for name in names {
            shards.push(Shard::open(&dir.join(name))?);
        }
        Ok(Self { shards, weight_map })
    }

    fn locate(&self, name: &str) -> Result<(usize, u64, &TensorMeta), String> {
        let shard_name = self
            .weight_map
            .get(name)
            .ok_or_else(|| format!("tensor {name} missing from model.safetensors.index.json"))?;
        let shard_id = self
            .shards
            .iter()
            .position(|s| s.path.file_name().and_then(|n| n.to_str()) == Some(shard_name.as_str()))
            .ok_or_else(|| format!("shard {shard_name} is not indexed"))?;
        let shard = &self.shards[shard_id];
        let meta = shard
            .tensors
            .get(name)
            .ok_or_else(|| format!("tensor {name} missing from {}", shard.path.display()))?;
        Ok((shard_id, shard.data_start + meta.data_offsets.0 as u64, meta))
    }

    fn skip(name: &str) -> bool {
        name.starts_with(VISION_PREFIX) || name.starts_with(MTP_PREFIX)
    }
}

impl Shard {
    fn open(path: &Path) -> Result<Self, String> {
        let file =
            File::open(path).map_err(|e| format!("failed to open {}: {e}", path.display()))?;
        let mut len_bytes = [0u8; 8];
        read_exact_at(&file, &mut len_bytes, 0)
            .map_err(|e| format!("{}: safetensors header length: {e}", path.display()))?;
        let len = u64::from_le_bytes(len_bytes) as usize;
        if len == 0 || len > (1 << 26) {
            return Err(format!("{}: implausible safetensors header length {len}", path.display()));
        }
        let mut header = vec![0u8; len];
        read_exact_at(&file, &mut header, 8)
            .map_err(|e| format!("{}: safetensors header: {e}", path.display()))?;
        let value: Value = serde_json::from_slice(&header)
            .map_err(|e| format!("{}: invalid safetensors header: {e}", path.display()))?;
        let data_start = 8 + len;
        let file_len = file
            .metadata()
            .map_err(|e| e.to_string())?
            .len();
        let mut tensors = HashMap::new();
        for (name, v) in value.as_object().ok_or("safetensors header is not an object")? {
            if name == "__metadata__" {
                continue;
            }
            let dtype = v
                .get("dtype")
                .and_then(Value::as_str)
                .ok_or_else(|| format!("{name}: no dtype"))?;
            let shape: Vec<usize> = v
                .get("shape")
                .and_then(Value::as_array)
                .ok_or_else(|| format!("{name}: no shape"))?
                .iter()
                .map(|s| s.as_u64().map(|n| n as usize).ok_or("invalid shape"))
                .collect::<Result<_, _>>()?;
            let offsets = v
                .get("data_offsets")
                .and_then(Value::as_array)
                .ok_or_else(|| format!("{name}: no data_offsets"))?;
            let start = offsets
                .first()
                .and_then(Value::as_u64)
                .ok_or("invalid data_offsets")? as usize;
            let end = offsets
                .get(1)
                .and_then(Value::as_u64)
                .ok_or("invalid data_offsets")? as usize;
            if end < start || data_start + end > file_len as usize {
                return Err(format!("{name}: tensor range outside {}", path.display()));
            }
            tensors.insert(
                name.clone(),
                TensorMeta {
                    name: name.clone(),
                    dtype: DType::from_str_tag(dtype)?,
                    shape,
                    data_offsets: (start, end),
                },
            );
        }
        Ok(Self { path: path.to_path_buf(), data_start: data_start as u64, tensors })
    }
}

// ---------------------------------------------------------------------------------------
// GPU layout construction
// ---------------------------------------------------------------------------------------

#[derive(Default)]
struct LayoutBuilder {
    sizes: Vec<usize>,
}

impl LayoutBuilder {
    fn add(&mut self, bytes: usize) -> usize {
        let id = self.sizes.len();
        self.sizes.push(bytes);
        id
    }

    fn total_bytes(&self) -> usize {
        self.sizes.iter().sum()
    }
}

#[allow(clippy::enum_variant_names)]
#[derive(Clone, Copy)]
enum HostSlot {
    PleScale(usize),
    PleOffsets(usize),
    PleVocabs(usize),
    PleMultipliers(usize),
}

#[derive(Default)]
struct HostValues {
    ple_scale: HashMap<usize, Vec<u8>>,
    ple_offsets: HashMap<usize, Vec<u8>>,
    ple_vocabs: HashMap<usize, Vec<u8>>,
    ple_multipliers: HashMap<usize, Vec<u8>>,
}

enum Dest {
    Raw { buf: usize, offset: usize },
    Fp8 { wbuf: usize, sbuf: usize, offset: usize, rows: usize, cols: usize },
    Host { slot: HostSlot },
}

struct Task {
    name: String,
    shard: usize,
    file_offset: u64,
    len: usize,
    dest: Dest,
}

#[derive(Clone, Copy)]
struct MatrixSlot {
    rows: usize,
    cols: usize,
    bf16: Option<usize>,
    fp8_w: Option<usize>,
    fp8_s: Option<usize>,
}

#[derive(Clone, Copy)]
struct HcSlots {
    norm: usize,
    down: usize,
    up: usize,
    inject: Option<usize>,
}

#[derive(Clone, Copy)]
enum StageSlots {
    Linear {
        qkv: MatrixSlot,
        z: MatrixSlot,
        a: usize,
        b: usize,
        conv: usize,
        alog: usize,
        dtbias: usize,
        norm: usize,
        out: MatrixSlot,
    },
    FullQsa {
        q: MatrixSlot,
        k: MatrixSlot,
        v: MatrixSlot,
        o: MatrixSlot,
        q_norm: usize,
        k_norm: usize,
        index_qk: usize,
        index_q_norm: usize,
        index_k_norm: usize,
    },
}

#[derive(Clone, Copy)]
struct PleSlots {
    shards: usize,
    d_ptrs: usize,
    offsets: usize,
    vocabs: usize,
    multipliers: usize,
    key: MatrixSlot,
    value: MatrixSlot,
    norm_key: usize,
    norm_query: usize,
    norm_conv: usize,
    conv: usize,
    shard_rows: usize,
    head_count: usize,
    multiplier_count: usize,
}

#[derive(Clone, Copy)]
struct MoeSlots {
    gate: usize,
    shared_gate: MatrixSlot,
    shared_up: MatrixSlot,
    shared_down: MatrixSlot,
    shared_gate_vec: usize,
    w13_packed: usize,
    w13_scale: usize,
    w13_scale2: usize,
    w13_input: usize,
    w2_packed: usize,
    w2_scale: usize,
    w2_scale2: usize,
    w2_input: usize,
}

struct LayerSlots {
    attn_hc: HcSlots,
    mlp_hc: HcSlots,
    stage: StageSlots,
    ple: Option<PleSlots>,
    moe: MoeSlots,
}

struct Layout {
    embed: usize,
    final_norm: usize,
    final_down: usize,
    final_up: usize,
    lm_head: MatrixSlot,
    layers: Vec<LayerSlots>,
}

fn add_tensor(
    index: &ShardIndex,
    tasks: &mut Vec<Task>,
    name: String,
    len: usize,
    dest: Dest,
) -> Result<(), String> {
    let (shard, file_offset, meta) = index.locate(&name)?;
    let actual = meta.data_offsets.1 - meta.data_offsets.0;
    if actual != len {
        return Err(format!(
            "{name}: expected {len} bytes, checkpoint declares {actual}"
        ));
    }
    tasks.push(Task { name, shard, file_offset, len, dest });
    Ok(())
}

fn add_scalar_into(
    index: &ShardIndex,
    tasks: &mut Vec<Task>,
    name: String,
    dtype: DType,
    dest: Dest,
) -> Result<(), String> {
    let (_, _, meta) = index.locate(&name)?;
    if meta.dtype != dtype || meta.shape.iter().product::<usize>() != 1 {
        return Err(format!("{name}: expected a {dtype:?} scalar, got {:?} {:?}", meta.dtype, meta.shape));
    }
    add_tensor(index, tasks, name, 4, dest)
}

fn add_raw(
    b: &mut LayoutBuilder,
    index: &ShardIndex,
    tasks: &mut Vec<Task>,
    name: String,
    dtype: DType,
    shape: &[usize],
) -> Result<usize, String> {
    let (_, _, meta) = index.locate(&name)?;
    if meta.dtype != dtype || meta.shape.as_slice() != shape {
        return Err(format!(
            "{name}: expected {dtype:?} {:?}, got {:?} {:?}",
            shape, meta.dtype, meta.shape
        ));
    }
    let len: usize = shape.iter().product();
    let buf = b.add(len * dtype.element_size_bytes());
    add_tensor(index, tasks, name, len * dtype.element_size_bytes(), Dest::Raw { buf, offset: 0 })?;
    Ok(buf)
}

fn add_matrix(
    b: &mut LayoutBuilder,
    index: &ShardIndex,
    tasks: &mut Vec<Task>,
    name: String,
    rows: usize,
    cols: usize,
    fp8: bool,
) -> Result<MatrixSlot, String> {
    let (_, _, meta) = index.locate(&name)?;
    if meta.dtype != DType::BF16 || meta.shape.as_slice() != [rows, cols] {
        return Err(format!(
            "{name}: expected BF16 [{rows}, {cols}], got {:?} {:?}",
            meta.dtype, meta.shape
        ));
    }
    let len = rows * cols * 2;
    if fp8 {
        let wbuf = b.add(rows * cols);
        let sbuf = b.add(rows * 4);
        add_tensor(
            index,
            tasks,
            name,
            len,
            Dest::Fp8 { wbuf, sbuf, offset: 0, rows, cols },
        )?;
        Ok(MatrixSlot {
            rows,
            cols,
            bf16: None,
            fp8_w: Some(wbuf),
            fp8_s: Some(sbuf),
        })
    } else {
        let buf = b.add(len);
        add_tensor(index, tasks, name, len, Dest::Raw { buf, offset: 0 })?;
        Ok(MatrixSlot {
            rows,
            cols,
            bf16: Some(buf),
            fp8_w: None,
            fp8_s: None,
        })
    }
}

#[allow(clippy::too_many_arguments)]
fn add_hc(
    b: &mut LayoutBuilder,
    index: &ShardIndex,
    tasks: &mut Vec<Task>,
    prefix: &str,
    hidden: usize,
    lowrank: usize,
    streams: usize,
    inject: bool,
) -> Result<HcSlots, String> {
    let wide = streams * hidden;
    let norm = add_raw(
        b,
        index,
        tasks,
        format!("{prefix}.hc_norm.weight"),
        DType::BF16,
        &[wide],
    )?;
    let down = add_matrix(
        b,
        index,
        tasks,
        format!("{prefix}.input_mix_weight_down.weight"),
        lowrank,
        wide,
        false,
    )?
    .bf16
    .unwrap();
    let up = add_matrix(
        b,
        index,
        tasks,
        format!("{prefix}.input_mix_weight_up.weight"),
        wide,
        lowrank,
        false,
    )?
    .bf16
    .unwrap();
    let inject = if inject {
        Some(
            add_matrix(
                b,
                index,
                tasks,
                format!("{prefix}.block_inject_weight.weight"),
                streams,
                wide,
                false,
            )?
            .bf16
            .unwrap(),
        )
    } else {
        None
    };
    Ok(HcSlots { norm, down, up, inject })
}

#[allow(clippy::too_many_arguments)]
fn build_layout(
    cfg: &Qwen4Config,
    index: &ShardIndex,
    b: &mut LayoutBuilder,
    tasks: &mut Vec<Task>,
    fp8_dense: bool,
) -> Result<Layout, String> {
    let h = cfg.hidden_size;
    let wide = cfg.hc_count * h;
    let lowrank = cfg.hc_lowrank;
    let e = cfg.num_experts;
    let inter = cfg.moe_intermediate_size;
    let shared = cfg.shared_expert_intermediate_size;
    let kd = cfg.linear_num_key_heads * cfg.linear_key_head_dim;
    let vd = cfg.linear_num_value_heads * cfg.linear_value_head_dim;
    let nv = cfg.linear_num_value_heads;
    let qdim = 2 * cfg.num_attention_heads * cfg.head_dim;
    let kvdim = cfg.num_key_value_heads * cfg.head_dim;
    let odim = cfg.num_attention_heads * cfg.head_dim;

    let embed = add_matrix(
        b,
        index,
        tasks,
        format!("{TEXT_PREFIX}embed_tokens.weight"),
        cfg.vocab_size,
        h,
        false,
    )?
    .bf16
    .unwrap();
    let final_hc = add_hc(
        b,
        index,
        tasks,
        &format!("{TEXT_PREFIX}hyper_connection_mixer"),
        h,
        lowrank,
        cfg.hc_count,
        false,
    )?;
    let lm_head = add_matrix(b, index, tasks, "lm_head.weight".into(), cfg.vocab_size, h, fp8_dense)?;

    let ple_layers = cfg.ple_layers_zero_based();
    let mut layer_slots = Vec::with_capacity(cfg.num_hidden_layers);
    for layer in 0..cfg.num_hidden_layers {
        let p = format!("{TEXT_PREFIX}layers.{layer}");
        let attn_hc = add_hc(
            b,
            index,
            tasks,
            &format!("{p}.attn_hyper_connection"),
            h,
            lowrank,
            cfg.hc_count,
            true,
        )?;
        let mlp_hc = add_hc(
            b,
            index,
            tasks,
            &format!("{p}.mlp_hyper_connection"),
            h,
            lowrank,
            cfg.hc_count,
            true,
        )?;
        let stage = if cfg.layer_kinds[layer] == Qwen4LayerKind::FullAttention {
            let a = format!("{p}.self_attn");
            let q = add_matrix(
                b,
                index,
                tasks,
                format!("{a}.q_proj.weight"),
                qdim,
                h,
                fp8_dense,
            )?;
            let k = add_matrix(
                b,
                index,
                tasks,
                format!("{a}.k_proj.weight"),
                kvdim,
                h,
                fp8_dense,
            )?;
            let v = add_matrix(
                b,
                index,
                tasks,
                format!("{a}.v_proj.weight"),
                kvdim,
                h,
                fp8_dense,
            )?;
            let o = add_matrix(
                b,
                index,
                tasks,
                format!("{a}.o_proj.weight"),
                h,
                odim,
                fp8_dense,
            )?;
            let indexer = format!("{a}.indexer");
            let index_heads = (cfg.indexer_n_heads + 1) * cfg.indexer_head_dim;
            StageSlots::FullQsa {
                q,
                k,
                v,
                o,
                q_norm: add_raw(
                    b,
                    index,
                    tasks,
                    format!("{a}.q_norm.weight"),
                    DType::BF16,
                    &[cfg.head_dim],
                )?,
                k_norm: add_raw(
                    b,
                    index,
                    tasks,
                    format!("{a}.k_norm.weight"),
                    DType::BF16,
                    &[cfg.head_dim],
                )?,
                index_qk: add_matrix(
                    b,
                    index,
                    tasks,
                    format!("{indexer}.index_qk_proj.weight"),
                    index_heads,
                    h,
                    false,
                )?
                .bf16
                .unwrap(),
                index_q_norm: add_raw(
                    b,
                    index,
                    tasks,
                    format!("{indexer}.q_layernorm.weight"),
                    DType::BF16,
                    &[cfg.indexer_head_dim],
                )?,
                index_k_norm: add_raw(
                    b,
                    index,
                    tasks,
                    format!("{indexer}.k_layernorm.weight"),
                    DType::BF16,
                    &[cfg.indexer_head_dim],
                )?,
            }
        } else {
            let a = format!("{p}.linear_attn");
            StageSlots::Linear {
                qkv: add_matrix(
                    b,
                    index,
                    tasks,
                    format!("{a}.in_proj_qkv.weight"),
                    2 * kd + vd,
                    h,
                    fp8_dense,
                )?,
                z: add_matrix(
                    b,
                    index,
                    tasks,
                    format!("{a}.in_proj_z.weight"),
                    vd,
                    h,
                    fp8_dense,
                )?,
                a: add_matrix(
                    b,
                    index,
                    tasks,
                    format!("{a}.in_proj_a.weight"),
                    nv,
                    h,
                    false,
                )?
                .bf16
                .unwrap(),
                b: add_matrix(
                    b,
                    index,
                    tasks,
                    format!("{a}.in_proj_b.weight"),
                    nv,
                    h,
                    false,
                )?
                .bf16
                .unwrap(),
                conv: add_raw(
                    b,
                    index,
                    tasks,
                    format!("{a}.conv1d.weight"),
                    DType::BF16,
                    &[2 * kd + vd, 1, cfg.linear_conv_kernel_dim],
                )?,
                alog: add_raw(
                    b,
                    index,
                    tasks,
                    format!("{a}.A_log"),
                    DType::BF16,
                    &[nv],
                )?,
                dtbias: add_raw(
                    b,
                    index,
                    tasks,
                    format!("{a}.dt_bias"),
                    DType::BF16,
                    &[nv],
                )?,
                norm: add_raw(
                    b,
                    index,
                    tasks,
                    format!("{a}.norm.weight"),
                    DType::BF16,
                    &[cfg.linear_key_head_dim],
                )?,
                out: add_matrix(
                    b,
                    index,
                    tasks,
                    format!("{a}.out_proj.weight"),
                    h,
                    vd,
                    fp8_dense,
                )?,
            }
        };

        let ple = if ple_layers.contains(&layer) {
            let ple = format!("{p}.ple");
            let emb = format!("{ple}.ple_embedding");
            let mut shard_bufs = Vec::new();
            let mut shard_rows = None;
            for s in 0..cfg.split_ngram_parts {
                let name = format!("{emb}.ngram_embedding.shard_{s}.weight");
                let (_, _, meta) = index.locate(&name)?;
                if meta.dtype != DType::F8E4M3 || meta.shape.len() != 2 || meta.shape[1] != h / 16 {
                    return Err(format!("{name}: expected F8_E4M3 [rows, {}]", h / 16));
                }
                let rows = meta.shape[0];
                if shard_rows.is_none() {
                    shard_rows = Some(rows);
                } else if shard_rows != Some(rows) {
                    return Err(format!("{name}: shard rows differ across PLE shards"));
                }
                let buf = b.add(rows * meta.shape[1]);
                add_tensor(
                    index,
                    tasks,
                    name,
                    rows * meta.shape[1],
                    Dest::Raw { buf, offset: 0 },
                )?;
                shard_bufs.push(buf);
            }
            let d_ptrs = b.add(cfg.split_ngram_parts * 8);
            let head_count = 2 * cfg.heads_per_ngram;
            let offsets_name = format!("{emb}.ngram_heads_offsets");
            let vocabs_name = format!("{emb}.ngram_heads_vocab_sizes");
            let multipliers_name = format!("{emb}.layer_multipliers");
            let (offsets, vocabs, multipliers) = (
                b.add(head_count * 8),
                b.add(head_count * 8),
                b.add(cfg.ngram_size * 8),
            );
            for (slot, name, count) in [
                (HostSlot::PleOffsets(layer), offsets_name, head_count),
                (HostSlot::PleVocabs(layer), vocabs_name, head_count),
                (HostSlot::PleMultipliers(layer), multipliers_name, cfg.ngram_size),
            ] {
                let (_, _, meta) = index.locate(&name)?;
                if meta.dtype != DType::I64 || meta.shape.iter().product::<usize>() != count {
                    return Err(format!("{name}: expected I64 [{count}]"));
                }
                let bytes = count * 8;
                add_tensor(index, tasks, name, bytes, Dest::Host { slot })?;
            }
            let scale_name = format!("{emb}.ngram_embedding.weight_scale");
            add_tensor(
                index,
                tasks,
                scale_name,
                4,
                Dest::Host { slot: HostSlot::PleScale(layer) },
            )?;
            let key = add_matrix(
                b,
                index,
                tasks,
                format!("{ple}.key_proj.weight"),
                wide,
                h,
                fp8_dense,
            )?;
            let value = add_matrix(
                b,
                index,
                tasks,
                format!("{ple}.value_proj.weight"),
                h,
                h,
                fp8_dense,
            )?;
            let norm_key = add_raw(
                b,
                index,
                tasks,
                format!("{ple}.norm_key.weight"),
                DType::BF16,
                &[wide],
            )?;
            let norm_query = add_raw(
                b,
                index,
                tasks,
                format!("{ple}.norm_query.weight"),
                DType::BF16,
                &[wide],
            )?;
            let norm_conv = add_raw(
                b,
                index,
                tasks,
                format!("{ple}.norm_conv.weight"),
                DType::BF16,
                &[wide],
            )?;
            let conv = add_raw(
                b,
                index,
                tasks,
                format!("{ple}.conv1d.weight"),
                DType::BF16,
                &[wide, 1, cfg.ple_conv_kernel_size],
            )?;
            Some(PleSlots {
                shards: shard_bufs[0],
                d_ptrs,
                offsets,
                vocabs,
                multipliers,
                key,
                value,
                norm_key,
                norm_query,
                norm_conv,
                conv,
                shard_rows: shard_rows.unwrap_or(0),
                head_count,
                multiplier_count: cfg.ngram_size,
            })
        } else {
            None
        };

        let m = format!("{p}.mlp");
        let gate = add_matrix(
            b,
            index,
            tasks,
            format!("{m}.gate.weight"),
            e,
            h,
            false,
        )?
        .bf16
        .unwrap();
        let shared_gate = add_matrix(
            b,
            index,
            tasks,
            format!("{m}.shared_expert.gate_proj.weight"),
            shared,
            h,
            fp8_dense,
        )?;
        let shared_up = add_matrix(
            b,
            index,
            tasks,
            format!("{m}.shared_expert.up_proj.weight"),
            shared,
            h,
            fp8_dense,
        )?;
        let shared_down = add_matrix(
            b,
            index,
            tasks,
            format!("{m}.shared_expert.down_proj.weight"),
            h,
            shared,
            fp8_dense,
        )?;
        let shared_gate_vec = add_matrix(
            b,
            index,
            tasks,
            format!("{m}.shared_expert_gate.weight"),
            1,
            h,
            false,
        )?
        .bf16
        .unwrap();
        let w13_packed = b.add(e * 2 * inter * (h / 2));
        let w13_scale = b.add(e * 2 * inter * (h / 16));
        let w13_scale2 = b.add(e * 2 * 4);
        let w13_input = b.add(e * 2 * 4);
        let w2_packed = b.add(e * h * (inter / 2));
        let w2_scale = b.add(e * h * (inter / 16));
        let w2_scale2 = b.add(e * 4);
        let w2_input = b.add(e * 4);
        for expert in 0..e {
            let ex = format!("{m}.experts.{expert}");
            for (proj, rows, cols, packed, scale, s2, input, row_base) in [
                ("gate_proj", inter, h / 2, w13_packed, w13_scale, w13_scale2, w13_input, 0),
                ("up_proj", inter, h / 2, w13_packed, w13_scale, w13_scale2, w13_input, inter),
                ("down_proj", h, inter / 2, w2_packed, w2_scale, w2_scale2, w2_input, 0),
            ] {
                let q = format!("{ex}.{proj}");
                let stride = if proj == "down_proj" { inter / 2 } else { h / 2 };
                let scale_stride = if proj == "down_proj" { inter / 16 } else { h / 16 };
                let packed_offset = (expert * (if proj == "down_proj" { h } else { 2 * inter }) + row_base) * stride;
                let scale_offset = (expert * (if proj == "down_proj" { h } else { 2 * inter }) + row_base) * scale_stride;
                add_tensor(
                    index,
                    tasks,
                    format!("{q}.weight"),
                    rows * cols,
                    Dest::Raw { buf: packed, offset: packed_offset },
                )?;
                add_tensor(
                    index,
                    tasks,
                    format!("{q}.weight_scale"),
                    // Packed U8 columns hold two FP4 values each, so one E4M3 block
                    // scale covers 8 packed bytes (16 dequantised values).
                    rows * (cols / 8),
                    Dest::Raw { buf: scale, offset: scale_offset },
                )?;
                let scalar_offset = if proj == "down_proj" {
                    expert * 4
                } else {
                    (expert * 2 + if proj == "gate_proj" { 0 } else { 1 }) * 4
                };
                add_scalar_into(
                    index,
                    tasks,
                    format!("{q}.weight_scale_2"),
                    DType::F32,
                    Dest::Raw { buf: s2, offset: scalar_offset },
                )?;
                add_scalar_into(
                    index,
                    tasks,
                    format!("{q}.input_scale"),
                    DType::F32,
                    Dest::Raw { buf: input, offset: scalar_offset },
                )?;
            }
        }
        let moe = MoeSlots {
            gate,
            shared_gate,
            shared_up,
            shared_down,
            shared_gate_vec,
            w13_packed,
            w13_scale,
            w13_scale2,
            w13_input,
            w2_packed,
            w2_scale,
            w2_scale2,
            w2_input,
        };
        layer_slots.push(LayerSlots { attn_hc, mlp_hc, stage, ple, moe });
    }

    // Verify we never read vision / MTP payloads.
    assert!(!tasks.iter().any(|t| ShardIndex::skip(&t.name)));
    Ok(Layout {
        embed,
        final_norm: final_hc.norm,
        final_down: final_hc.down,
        final_up: final_hc.up,
        lm_head,
        layers: layer_slots,
    })
}

fn take(arena: &mut [Option<DeviceBuffer>], id: usize) -> DeviceBuffer {
    arena[id].take().expect("GPU buffer was already consumed")
}

fn dense(arena: &mut [Option<DeviceBuffer>], slot: MatrixSlot) -> DenseMatrix {
    DenseMatrix {
        weights: take(arena, slot.fp8_w.or(slot.bf16).expect("matrix has no weights")),
        scales: slot.fp8_s.map(|id| take(arena, id)),
        rows: slot.rows,
        cols: slot.cols,
    }
}

fn host_i64(values: &[u8], count: usize, label: &str) -> Result<Vec<i64>, String> {
    if values.len() != count * 8 {
        return Err(format!("{label}: expected {} bytes, got {}", count * 8, values.len()));
    }
    Ok(values
        .as_chunks::<8>()
        .0
        .iter()
        .map(|c| i64::from_le_bytes(*c))
        .collect())
}

fn host_f32(values: &[u8], label: &str) -> Result<f32, String> {
    if values.len() != 4 {
        return Err(format!("{label}: expected 4 bytes, got {}", values.len()));
    }
    Ok(f32::from_le_bytes(values.try_into().unwrap()))
}

fn build_weights(
    cfg: &Qwen4Config,
    layout: &Layout,
    arena: &mut [Option<DeviceBuffer>],
    mut host: HostValues,
    fp8_dense: bool,
) -> Result<Qwen4Weights, String> {
    let final_hc = Qwen4HcWeights {
        hc_norm_bf16: take(arena, layout.final_norm),
        mix_down_bf16: take(arena, layout.final_down),
        mix_up_bf16: take(arena, layout.final_up),
        block_inject_bf16: None,
    };
    let mut layers = Vec::with_capacity(layout.layers.len());
    for (layer, slots) in layout.layers.iter().enumerate() {
        let mut hc = |s: &HcSlots| Qwen4HcWeights {
            hc_norm_bf16: take(arena, s.norm),
            mix_down_bf16: take(arena, s.down),
            mix_up_bf16: take(arena, s.up),
            block_inject_bf16: s.inject.map(|id| take(arena, id)),
        };
        let attn_hc = hc(&slots.attn_hc);
        let mlp_hc = hc(&slots.mlp_hc);
        let stage = match slots.stage {
            StageSlots::Linear { qkv, z, a, b, conv, alog, dtbias, norm, out } => Qwen4StageWeights::Linear {
                in_proj_qkv: dense(arena, qkv),
                in_proj_z: dense(arena, z),
                in_proj_a_bf16: take(arena, a),
                in_proj_b_bf16: take(arena, b),
                conv1d_bf16: take(arena, conv),
                a_log_bf16: take(arena, alog),
                dt_bias_bf16: take(arena, dtbias),
                norm_bf16: take(arena, norm),
                out_proj: dense(arena, out),
            },
            StageSlots::FullQsa { q, k, v, o, q_norm, k_norm, index_qk, index_q_norm, index_k_norm } => {
                Qwen4StageWeights::FullQsa {
                    q_proj: dense(arena, q),
                    k_proj: dense(arena, k),
                    v_proj: dense(arena, v),
                    o_proj: dense(arena, o),
                    q_norm_bf16: take(arena, q_norm),
                    k_norm_bf16: take(arena, k_norm),
                    index_qk_proj_bf16: take(arena, index_qk),
                    index_q_norm_bf16: take(arena, index_q_norm),
                    index_k_norm_bf16: take(arena, index_k_norm),
                }
            }
        };
        let ple = match slots.ple {
            None => None,
            Some(p) => {
                let mut shards = Vec::with_capacity(cfg.split_ngram_parts);
                for i in 0..cfg.split_ngram_parts {
                    shards.push(take(arena, p.shards + i));
                }
                let ptrs: Vec<u64> = shards.iter().map(|s| s.as_device_ptr()).collect();
                let d_ptrs = take(arena, p.d_ptrs);
                copy_to_device_sync(d_ptrs.as_device_ptr(), bytemuck_u64(&ptrs))
                    .map_err(|e| e.to_string())?;
                let offsets = host_i64(
                    &host.ple_offsets.remove(&layer).ok_or("missing PLE offsets")?,
                    p.head_count,
                    "PLE ngram_heads_offsets",
                )?;
                let vocabs = host_i64(
                    &host.ple_vocabs.remove(&layer).ok_or("missing PLE vocab sizes")?,
                    p.head_count,
                    "PLE ngram_heads_vocab_sizes",
                )?;
                let multipliers = host_i64(
                    &host.ple_multipliers.remove(&layer).ok_or("missing PLE multipliers")?,
                    p.multiplier_count,
                    "PLE layer_multipliers",
                )?;
                let mut offsets_host = [0i64; 16];
                let mut vocabs_host = [0i64; 16];
                let mut multipliers_host = [0i64; 3];
                offsets_host[..offsets.len().min(16)].copy_from_slice(&offsets[..offsets.len().min(16)]);
                vocabs_host[..vocabs.len().min(16)].copy_from_slice(&vocabs[..vocabs.len().min(16)]);
                multipliers_host[..multipliers.len().min(3)]
                    .copy_from_slice(&multipliers[..multipliers.len().min(3)]);
                let offsets_dev = take(arena, p.offsets);
                let vocabs_dev = take(arena, p.vocabs);
                let multipliers_dev = take(arena, p.multipliers);
                use bare_cuda::copy_to_device_sync;
                copy_to_device_sync(offsets_dev.as_device_ptr(), bytemuck_i64(&offsets))
                    .map_err(|e| e.to_string())?;
                copy_to_device_sync(vocabs_dev.as_device_ptr(), bytemuck_i64(&vocabs))
                    .map_err(|e| e.to_string())?;
                copy_to_device_sync(multipliers_dev.as_device_ptr(), bytemuck_i64(&multipliers))
                    .map_err(|e| e.to_string())?;
                Some(Qwen4PleWeights {
                    shards_fp8: shards,
                    d_shard_ptrs: d_ptrs,
                    shard_rows: p.shard_rows,
                    weight_scale: host_f32(
                        &host.ple_scale.remove(&layer).ok_or("missing PLE weight_scale")?,
                        "PLE weight_scale",
                    )?,
                    heads_offsets_i64: offsets_dev,
                    heads_offsets_host: offsets_host,
                    heads_vocab_sizes_i64: vocabs_dev,
                    heads_vocab_sizes_host: vocabs_host,
                    layer_multipliers_i64: multipliers_dev,
                    layer_multipliers_host: multipliers_host,
                    key_proj: dense(arena, p.key),
                    value_proj: dense(arena, p.value),
                    norm_key_bf16: take(arena, p.norm_key),
                    norm_query_bf16: take(arena, p.norm_query),
                    norm_conv_bf16: take(arena, p.norm_conv),
                    conv1d_bf16: take(arena, p.conv),
                })
            }
        };
        let m = &slots.moe;
        let moe = Qwen4MoeWeights {
            router_gate_bf16: take(arena, m.gate),
            shared_gate: dense(arena, m.shared_gate),
            shared_up: dense(arena, m.shared_up),
            shared_down: dense(arena, m.shared_down),
            shared_expert_gate_bf16: take(arena, m.shared_gate_vec),
            w13_packed: take(arena, m.w13_packed),
            w13_scale: take(arena, m.w13_scale),
            w13_scale2: take(arena, m.w13_scale2),
            w13_input_scale: take(arena, m.w13_input),
            w2_packed: take(arena, m.w2_packed),
            w2_scale: take(arena, m.w2_scale),
            w2_scale2: take(arena, m.w2_scale2),
            w2_input_scale: take(arena, m.w2_input),
        };
        layers.push(Qwen4LayerWeights { attn_hc, mlp_hc, stage, ple, moe });
    }
    let embed = take(arena, layout.embed);
    let lm_head = dense(arena, layout.lm_head);
    Ok(Qwen4Weights {
        config: cfg.clone(),
        embed_tokens_bf16: embed,
        final_hc,
        lm_head,
        layers,
        fp8_dense,
        stats: Qwen4UploadStats::default(),
    })
}

fn bytemuck_u64(values: &[u64]) -> &[u8] {
    // SAFETY: u64 is `Copy` with no invalid bit patterns; read-only view.
    unsafe { std::slice::from_raw_parts(values.as_ptr() as *const u8, values.len() * 8) }
}

fn bytemuck_i64(values: &[i64]) -> &[u8] {
    // SAFETY: i64 is `Copy` with no invalid bit patterns; read-only view.
    unsafe { std::slice::from_raw_parts(values.as_ptr() as *const u8, values.len() * 8) }
}

#[cfg(test)]
mod tests {
    use super::*;
    use bare_cuda::{copy_from_device_sync, CudaDevice};
    use bare_runtime::mem_guard::MemoryGuardConfig;
    use std::collections::BTreeMap;

    const SYNTH: &str = "/tmp/qwen4-synth";

    fn synth_dir() -> Option<PathBuf> {
        let dir = PathBuf::from(SYNTH);
        dir.join("config.json").is_file().then_some(dir)
    }

    fn load(fp8_dense: bool) -> Option<(Qwen4Weights, CudaContext)> {
        let dir = synth_dir()?;
        if CudaDevice::count().ok()? <= 0 {
            return None;
        }
        let device = CudaDevice::get(0).ok()?;
        let ctx = CudaContext::primary(&device).ok()?;
        let guard = MemoryGuard::new(MemoryGuardConfig::default());
        let weights = crate::load_or_skip_for_headroom(Qwen4Weights::from_dir(
            &dir, &ctx, &guard, fp8_dense,
        ))?;
        Some((weights, ctx))
    }

    fn index_names(dir: &Path) -> BTreeMap<String, String> {
        let text = std::fs::read_to_string(dir.join("model.safetensors.index.json")).unwrap();
        let value: Value = serde_json::from_str(&text).unwrap();
        value
            .get("weight_map")
            .unwrap()
            .as_object()
            .unwrap()
            .iter()
            .map(|(k, v)| (k.clone(), v.as_str().unwrap().to_string()))
            .collect()
    }

    fn raw_view(dir: &Path, map: &BTreeMap<String, String>, name: &str) -> Vec<u8> {
        let archive = crate::safetensors::SafetensorsArchive::open(dir.join(&map[name])).unwrap();
        archive.get(name).unwrap().data.to_vec()
    }

    fn device_bytes(ptr: u64, len: usize) -> Vec<u8> {
        let mut out = vec![0u8; len];
        copy_from_device_sync(&mut out, ptr).unwrap();
        out
    }

    fn e4m3_value(code: u8) -> f32 {
        let (s, e, m) = ((code >> 7) & 1, ((code >> 3) & 0xf) as i32, (code & 7) as f32);
        let v = if e == 0 {
            m / 8.0 * 2f32.powi(-6)
        } else {
            (1.0 + m / 8.0) * 2f32.powi(e - 7)
        };
        if s == 1 { -v } else { v }
    }

    fn e4m3_ref(x: f32) -> u8 {
        let val = |b: u8| {
            let (s, e, m) = ((b >> 7) & 1, ((b >> 3) & 0xf) as i32, (b & 7) as f32);
            let v = if e == 0 {
                m / 8.0 * 2f32.powi(-6)
            } else {
                (1.0 + m / 8.0) * 2f32.powi(e - 7)
            };
            if s == 1 { -v } else { v }
        };
        let table: Vec<f32> = (0u8..0x7f).map(val).collect();
        let a = x.abs();
        let code = if a >= table[126] {
            126
        } else {
            let mut i = 0;
            while table[i + 1] < a {
                i += 1;
            }
            let lo = table[i];
            let hi = table[i + 1];
            if a - lo < hi - a {
                i
            } else if a - lo > hi - a {
                i + 1
            } else if i % 2 == 0 {
                i
            } else {
                i + 1
            }
        } as u8;
        if x < 0.0 { code | 0x80 } else { code }
    }

    #[test]
    fn host_e4m3_matches_table_reference() {
        let mut mismatches = Vec::new();
        for i in 0..20_000u32 {
            let x = (i as f32 / 20_000.0) * 896.0 - 448.0;
            let got = super::e4m3_rne(x);
            let want = e4m3_ref(x);
            if got != want && mismatches.len() < 8 {
                mismatches.push((x, got, want));
            }
        }
        assert!(mismatches.is_empty(), "{mismatches:?}");
    }

    #[test]
    fn synth_bf16_upload_matches_expert_and_ple_bytes() {
        let Some((weights, _ctx)) = load(false) else { return };
        let dir = synth_dir().unwrap();
        let map = index_names(&dir);
        let cfg = &weights.config;
        assert_eq!(weights.layers.len(), cfg.num_hidden_layers);
        assert_eq!(weights.lm_head.format(), DenseFormat::Bf16);
        assert_eq!(weights.stats.shards, 3);
        assert!(weights.stats.bytes_read > 700_000_000);
        assert_eq!(weights.total_gpu_bytes(), weights.stats.gpu_bytes);
        eprintln!(
            "Qwen4 synth BF16: {} tensors, {} bytes read, {} GPU bytes, {} ms",
            weights.stats.tensors,
            weights.stats.bytes_read,
            weights.stats.gpu_bytes,
            weights.stats.elapsed_ms
        );

        let hidden = cfg.hidden_size;
        let inter = cfg.moe_intermediate_size;
        let e = cfg.num_experts;
        let w13_rows = 2 * inter;
        let w13_cols = hidden / 2;
        let w2_cols = inter / 2;

        // Zero expert (layer 0, expert 5) stays all-zero in the repacked buffers.
        let zero = &weights.layers[0].moe;
        let zero_packed = device_bytes(
            zero.w13_packed.as_device_ptr() + (5 * w13_rows * w13_cols) as u64,
            w13_rows * w13_cols,
        );
        assert!(zero_packed.iter().all(|&b| b == 0));
        let zero_scale = device_bytes(
            zero.w13_scale.as_device_ptr() + (5 * w13_rows * (hidden / 16)) as u64,
            w13_rows * (hidden / 16),
        );
        assert!(zero_scale.iter().all(|&b| b == 0));
        let zero_w2 = device_bytes(
            zero.w2_packed.as_device_ptr() + (5 * hidden * w2_cols) as u64,
            hidden * w2_cols,
        );
        assert!(zero_w2.iter().all(|&b| b == 0));

        // Repacked bytes of two nonzero experts match the raw safetensors payloads.
        for (layer, expert) in [(0usize, 0usize), (5usize, e - 1)] {
            let moe = &weights.layers[layer].moe;
            for (proj, rows, cols, buf, row_base) in [
                ("gate_proj", inter, w13_cols, moe.w13_packed.as_device_ptr(), 0),
                ("up_proj", inter, w13_cols, moe.w13_packed.as_device_ptr(), inter),
                ("down_proj", hidden, w2_cols, moe.w2_packed.as_device_ptr(), 0),
            ] {
                let name = format!(
                    "{}layers.{layer}.mlp.experts.{expert}.{proj}.weight",
                    TEXT_PREFIX
                );
                let raw = raw_view(&dir, &map, &name);
                let stride = rows * cols;
                let offset = (expert * (if proj == "down_proj" { hidden } else { w13_rows }) + row_base)
                    * cols;
                let got = device_bytes(buf + offset as u64, stride);
                assert_eq!(got, raw, "{name}");
            }
            let s2 = device_bytes(moe.w13_scale2.as_device_ptr(), e * 8);
            let gate_s2 = f32::from_le_bytes(s2[expert * 8..expert * 8 + 4].try_into().unwrap());
            let raw_s2 = raw_view(
                &dir,
                &map,
                &format!("{}layers.{layer}.mlp.experts.{expert}.gate_proj.weight_scale_2", TEXT_PREFIX),
            );
            assert_eq!(gate_s2, f32::from_le_bytes(raw_s2[..4].try_into().unwrap()));
        }

        // PLE pointer table and host metadata.
        let ple = weights.layers.iter().find_map(|l| l.ple.as_ref()).unwrap();
        let ptrs = device_bytes(ple.d_shard_ptrs.as_device_ptr(), cfg.split_ngram_parts * 8);
        for (i, chunk) in ptrs.as_chunks::<8>().0.iter().enumerate() {
            assert_eq!(
                u64::from_le_bytes(*chunk),
                ple.shards_fp8[i].as_device_ptr()
            );
        }
        assert_eq!(ple.heads_offsets_host.len(), 16);
        assert_eq!(ple.heads_vocab_sizes_host.len(), 16);
        assert_eq!(ple.layer_multipliers_host.len(), 3);
        assert!(ple.layer_multipliers_host.iter().any(|&v| v != 0));
        assert!(ple.weight_scale > 0.0);
    }

    #[test]
    fn synth_fp8_dense_upload_dequantizes_with_high_cosine() {
        let Some((weights, _ctx)) = load(true) else { return };
        assert_eq!(weights.lm_head.format(), DenseFormat::Fp8Rowwise);
        assert!(weights.stats.fp8_tensors > 0);
        eprintln!(
            "Qwen4 synth --fp8-dense: {} tensors, {} bytes read, {} GPU bytes, {} fp8 tensors, {} ms",
            weights.stats.tensors,
            weights.stats.bytes_read,
            weights.stats.gpu_bytes,
            weights.stats.fp8_tensors,
            weights.stats.elapsed_ms
        );
        let dir = synth_dir().unwrap();
        let map = index_names(&dir);
        let cols = weights.config.hidden_size;
        let rows = 8;
        let raw = raw_view(&dir, &map, "lm_head.weight");
        let codes = device_bytes(weights.lm_head.weight_ptr(), rows * cols);
        let scales = device_bytes(weights.lm_head.scale_ptr().unwrap(), rows * 4);
        let mut dot = 0f64;
        let mut norm_a = 0f64;
        let mut norm_b = 0f64;
        for row in 0..rows {
            let scale = f32::from_le_bytes(scales[row * 4..row * 4 + 4].try_into().unwrap());
            for col in 0..cols {
                let bits = u16::from_le_bytes(raw[row * cols * 2 + col * 2..row * cols * 2 + col * 2 + 2].try_into().unwrap());
                let a = f32::from_bits((bits as u32) << 16) as f64;
                let b = (e4m3_value(codes[row * cols + col]) * scale) as f64;
                dot += a * b;
                norm_a += a * a;
                norm_b += b * b;
            }
        }
        let cosine = dot / (norm_a * norm_b).sqrt();
        assert!(cosine > 0.9995, "rowwise FP8 cosine {cosine}");
        // A dead BF16 LM-head copy must not exist: the matrix has no BF16 variant.
        assert!(weights.lm_head.scale_ptr().is_some());
    }
}
