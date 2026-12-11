//! Qwen4 serving lanes, paged QSA storage, and turn-boundary checkpoints.

use std::path::Path;
use std::sync::Mutex;
use std::time::Instant;

use bare_cuda::qwen4_kernels::QsaCache;
use bare_cuda::{copy_device_async, CudaStream, DeviceBuffer};
use serde_json::Value;

use crate::qwen4_cache::{
    Qwen4CacheUse, Qwen4DeviceStateView, Qwen4DrafterStateView, Qwen4PrefixCache, Qwen4Snapshot,
};
use crate::qwen4_protocol::{
    ChatOptions, ChatValue, Qwen4ChatEncoder, Qwen4StreamEvent, Qwen4StreamParser, Qwen4Tokenizer,
};
use crate::sampling::{logits_to_probs, sample_from_probs, sample_residual, Rng, SamplingParams};
use crate::structured::{Schema, StructuredEvent, StructuredSampler, TokenVocabulary};
use crate::{
    BareModelEngine, DFlash2Engine, DraftShortlist, Qwen4Config, SpecTargetEngine, SuffixLookup,
};

pub const MAX_QWEN4_LANES: usize = 8;
pub const DEFAULT_QWEN4_CONTEXT: usize = 262_144;
pub const MAX_QWEN4_CONTEXT: usize = 1_048_576;
const KV_ROW_BYTES: usize = 2 * 256 * 2;
const VERIFY_ROWS: usize = 8;

fn cuda_error(error: bare_cuda::CudaError) -> String {
    error.to_string()
}

fn buffer(bytes: usize) -> Result<DeviceBuffer, String> {
    DeviceBuffer::alloc(bytes).map_err(cuda_error)
}

fn checked_size(factors: &[usize]) -> Result<usize, String> {
    factors
        .iter()
        .try_fold(1usize, |size, &n| size.checked_mul(n))
        .ok_or_else(|| "Qwen4 buffer size overflow".into())
}

struct KvPair {
    k: DeviceBuffer,
    v: DeviceBuffer,
}

impl KvPair {
    fn new(bytes: usize) -> Result<Self, String> {
        Ok(Self {
            k: buffer(bytes)?,
            v: buffer(bytes)?,
        })
    }
}

struct PageSlots {
    free: Vec<i32>,
    lanes: Vec<Vec<i32>>,
    max_per_lane: usize,
}

impl PageSlots {
    fn new(pages: i32, lanes: usize, max_per_lane: usize) -> Self {
        Self {
            free: (0..pages).rev().collect(),
            lanes: vec![Vec::new(); lanes],
            max_per_lane,
        }
    }

    fn reserve(&mut self, lane: usize, needed: usize) -> Result<usize, String> {
        let pages = self.lanes.get_mut(lane).ok_or("invalid Qwen4 lane index")?;
        let old = pages.len();
        let missing = needed.saturating_sub(old);
        if needed > self.max_per_lane {
            return Err("Qwen4 context capacity exceeded".into());
        }
        if missing > self.free.len() {
            return Err("Qwen4 KV page pool exhausted".into());
        }
        pages.extend(self.free.drain(self.free.len() - missing..).rev());
        Ok(old)
    }

    fn truncate(&mut self, lane: usize, remaining: usize) {
        let pages = &mut self.lanes[lane];
        if remaining < pages.len() {
            self.free.extend(pages.drain(remaining..).rev());
        }
    }
}

/// One physical page rectangle per QSA layer. Each token consumes one row in
/// the lane's persistent table. Unassigned logical context consumes no pages.
/// Construct and operate this pool under the adapter's current CUDA context.
pub struct Qwen4PagedKvPool {
    layers: Vec<KvPair>,
    slots: PageSlots,
    d_block_tables: Vec<DeviceBuffer>,
    page_size: usize,
    max_seq_len: usize,
}

impl Qwen4PagedKvPool {
    pub fn new(
        qsa_layers: usize,
        num_pages: usize,
        page_size: usize,
        lanes: usize,
        max_seq_len: usize,
    ) -> Result<Self, String> {
        if !matches!(page_size, 64 | 256)
            || !(1..=MAX_QWEN4_LANES).contains(&lanes)
            || !(1..=MAX_QWEN4_CONTEXT).contains(&max_seq_len)
            || qsa_layers == 0
            || num_pages == 0
        {
            return Err("invalid Qwen4 KV pool geometry".into());
        }
        let count = i32::try_from(num_pages).map_err(|_| "too many Qwen4 KV pages")?;
        let per_lane = max_seq_len.div_ceil(page_size);
        let bytes = checked_size(&[num_pages, page_size, KV_ROW_BYTES])?;
        let layers = (0..qsa_layers)
            .map(|_| KvPair::new(bytes))
            .collect::<Result<_, _>>()?;
        let d_block_tables = (0..lanes)
            .map(|_| buffer(per_lane * 4))
            .collect::<Result<_, _>>()?;
        Ok(Self {
            layers,
            slots: PageSlots::new(count, lanes, per_lane),
            d_block_tables,
            page_size,
            max_seq_len,
        })
    }

    pub fn free_pages(&self) -> usize {
        self.slots.free.len()
    }

    /// Ensure capacity before forwarding prefill, decode, or tentative verify
    /// rows. Upload completes before the block table can be consumed.
    pub fn reserve(&mut self, lane: usize, rows: usize, stream: &CudaStream) -> Result<(), String> {
        if rows > self.max_seq_len {
            return Err("Qwen4 context capacity exceeded".into());
        }
        let needed = rows.div_ceil(self.page_size);
        let old = self.slots.reserve(lane, needed)?;
        if needed <= old {
            return Ok(());
        }
        let table = &self.slots.lanes[lane];
        let bytes: Vec<_> = table.iter().flat_map(|page| page.to_ne_bytes()).collect();
        let copy = self.d_block_tables[lane].copy_from_host(&bytes, stream);
        let synced = stream.synchronize();
        if let Err(error) = copy.and(synced) {
            self.slots.truncate(lane, old);
            return Err(cuda_error(error));
        }
        Ok(())
    }

    /// Reclaim pages after cancellation, a rejected suffix, or lane release.
    /// The stream must be the one that last used this lane.
    pub fn truncate(
        &mut self,
        lane: usize,
        rows: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        if lane >= self.d_block_tables.len() {
            return Err("invalid Qwen4 lane index".into());
        }
        stream.synchronize().map_err(cuda_error)?;
        self.slots.truncate(lane, rows.div_ceil(self.page_size));
        Ok(())
    }

    pub fn qsa_cache(&self, lane: usize, layer: usize) -> Option<QsaCache> {
        let kv = self.layers.get(layer)?;
        let table = self.d_block_tables.get(lane)?;
        Some(QsaCache {
            k: kv.k.as_device_ptr(),
            v: kv.v.as_device_ptr(),
            block_table: table.as_device_ptr(),
            page_size: self.page_size as i32,
        })
    }

    fn transfer(
        &self,
        lane: usize,
        linear: &[KvPair],
        rows: usize,
        stream: &CudaStream,
        restore: bool,
    ) -> Result<(), String> {
        let pages = self
            .slots
            .lanes
            .get(lane)
            .ok_or("invalid Qwen4 lane index")?;
        let page_count = rows.div_ceil(self.page_size);
        if page_count > pages.len() || self.layers.len() != linear.len() {
            return Err("invalid Qwen4 checkpoint page geometry".into());
        }
        let queued = (|| {
            for (paged, contiguous) in self.layers.iter().zip(linear) {
                for (index, &page) in pages[..page_count].iter().enumerate() {
                    let base = index * self.page_size;
                    let bytes = (rows - base).min(self.page_size) * KV_ROW_BYTES;
                    for (gpu, stage) in [(&paged.k, &contiguous.k), (&paged.v, &contiguous.v)] {
                        let physical = gpu.as_device_ptr()
                            + (page as usize * self.page_size * KV_ROW_BYTES) as u64;
                        let logical = stage.as_device_ptr() + (base * KV_ROW_BYTES) as u64;
                        let (dst, src) = if restore {
                            (physical, logical)
                        } else {
                            (logical, physical)
                        };
                        copy_device_async(dst, src, bytes, stream).map_err(cuda_error)?;
                    }
                }
            }
            Ok(())
        })();
        let synced = stream.synchronize().map_err(cuda_error);
        queued.and(synced)
    }
}

/// Device-owned recurrent and indexer state for one lane. The GPU backend uses
/// the addresses returned by the state view and the pool's QsaCache handles.
pub struct Qwen4LaneState {
    linear_conv: Vec<DeviceBuffer>,
    linear_ssm: Vec<DeviceBuffer>,
    ple_tokens: Vec<DeviceBuffer>,
    ple_conv: Vec<DeviceBuffer>,
    indexer_blocks: Vec<DeviceBuffer>,
    indexer_tail: Vec<DeviceBuffer>,
    logits: DeviceBuffer,
    config: Qwen4Config,
    max_seq_len: usize,
}

impl Qwen4LaneState {
    pub fn new(config: &Qwen4Config, max_seq_len: usize) -> Result<Self, String> {
        if max_seq_len == 0
            || max_seq_len > MAX_QWEN4_CONTEXT
            || max_seq_len > config.max_position_embeddings
            || config.indexer_compress_ratio == 0
            || config.num_key_value_heads != 2
            || config.head_dim != 256
            || config.linear_key_head_dim != config.linear_value_head_dim
        {
            return Err("invalid Qwen4 lane context size".into());
        }
        let linear = config.linear_attention_layers().len();
        let qsa = config.full_attention_layers().len();
        let ple = config.ple_layer_ids.len();
        let conv = checked_size(&[config.hc_count, config.hidden_size])?;
        let alloc = |count, size| {
            (0..count)
                .map(|_| buffer(size))
                .collect::<Result<Vec<_>, _>>()
        };
        Ok(Self {
            linear_conv: alloc(linear, checked_size(&[3, conv, 2])?)?,
            linear_ssm: alloc(
                linear,
                checked_size(&[
                    config.linear_num_value_heads,
                    config.linear_key_head_dim,
                    config.linear_value_head_dim,
                    4,
                ])?,
            )?,
            ple_tokens: alloc(ple, 2 * 4)?,
            ple_conv: alloc(ple, checked_size(&[9, conv, 2])?)?,
            indexer_blocks: alloc(
                qsa,
                checked_size(&[
                    max_seq_len.div_ceil(config.indexer_compress_ratio),
                    config.indexer_head_dim,
                    2,
                ])?,
            )?,
            indexer_tail: alloc(qsa, checked_size(&[16, config.indexer_head_dim, 2])?)?,
            logits: buffer(checked_size(&[config.vocab_size, 4])?)?,
            config: config.clone(),
            max_seq_len,
        })
    }

    pub fn reset(&mut self, stream: &CudaStream) -> Result<(), String> {
        for slot in self
            .linear_conv
            .iter_mut()
            .chain(&mut self.linear_ssm)
            .chain(&mut self.ple_conv)
            .chain(&mut self.indexer_blocks)
            .chain(&mut self.indexer_tail)
            .chain(std::iter::once(&mut self.logits))
        {
            slot.memset_zero(stream).map_err(cuda_error)?;
        }
        stream.synchronize().map_err(cuda_error)?;
        for slot in &self.ple_tokens {
            let hist: Vec<_> = [self.config.ple_eos_token_id; 2]
                .iter()
                .flat_map(|id| id.to_ne_bytes())
                .collect();
            bare_cuda::copy_to_device_sync(slot.as_device_ptr(), &hist).map_err(cuda_error)?;
        }
        stream.synchronize().map_err(cuda_error)
    }

    /// Fixed-state addresses. K/V are described separately by the paged pool.
    /// Use the checkpoint methods to supply contiguous K/V to the cache codec.
    pub fn view(&self, pos: usize, drafter: Option<Qwen4DrafterStateView>) -> Qwen4DeviceStateView {
        let c = &self.config;
        let pointers =
            |buffers: &[DeviceBuffer]| buffers.iter().map(DeviceBuffer::as_device_ptr).collect();
        Qwen4DeviceStateView {
            pos,
            vocab_size: c.vocab_size,
            num_linear: self.linear_conv.len(),
            num_qsa: self.indexer_blocks.len(),
            num_ple: self.ple_tokens.len(),
            kv_heads: c.num_key_value_heads,
            head_dim: c.head_dim,
            indexer_head_dim: c.indexer_head_dim,
            indexer_compress_ratio: c.indexer_compress_ratio,
            conv_dim: c.hidden_size * c.hc_count,
            ssm_heads: c.linear_num_value_heads,
            ssm_dim: c.linear_key_head_dim,
            linear_conv_bf16: pointers(&self.linear_conv),
            linear_ssm_f32: pointers(&self.linear_ssm),
            qsa_indexer_block_keys_bf16: pointers(&self.indexer_blocks),
            qsa_indexer_raw_tail_bf16: pointers(&self.indexer_tail),
            ple_token_hist_u32: pointers(&self.ple_tokens),
            ple_conv_hist_bf16: pointers(&self.ple_conv),
            logits_ptr: self.logits.as_device_ptr(),
            drafter,
            ..Default::default()
        }
    }

    fn staging(
        &self,
        mut view: Qwen4DeviceStateView,
    ) -> Result<(Vec<KvPair>, Qwen4DeviceStateView), String> {
        if view.pos > self.max_seq_len {
            return Err("checkpoint exceeds lane context".into());
        }
        let bytes = view.pos * KV_ROW_BYTES;
        let staging: Vec<_> = (0..view.num_qsa)
            .map(|_| KvPair::new(bytes))
            .collect::<Result<_, _>>()?;
        view.qsa_k_bf16 = staging.iter().map(|p| p.k.as_device_ptr()).collect();
        view.qsa_v_bf16 = staging.iter().map(|p| p.v.as_device_ptr()).collect();
        Ok((staging, view))
    }

    pub fn store(
        &self,
        pool: &Qwen4PagedKvPool,
        lane: usize,
        stream: &CudaStream,
        cache: &mut Qwen4PrefixCache,
        tokens: &[u32],
        drafter: Option<Qwen4DrafterStateView>,
    ) -> Result<bool, String> {
        let view = self.view(tokens.len(), drafter);
        let payload = view.payload_bytes(view.pos);
        let snapshot_bytes = payload + std::mem::size_of_val(tokens);
        let staging_bytes = 2 * view.num_qsa * view.pos * KV_ROW_BYTES;
        // Capture holds a packed payload and a separate logits scratch copy.
        let capture_bytes = payload + view.vocab_size * size_of::<f32>();
        let save_in_ram = cache.prepare_memory(snapshot_bytes, staging_bytes + capture_bytes);
        let spill = cache
            .ssd_tier()
            .and_then(|tier| tier.spill_staging_growth(tokens.len(), payload, cache.active_adapter()))
            .is_some_and(|growth| {
                // Packing also needs one payload and copies of the token history.
                let transfer_bytes = growth + payload + 3 * std::mem::size_of_val(tokens);
                cache.has_headroom(staging_bytes + transfer_bytes)
            });
        if !save_in_ram && !spill {
            return Ok(false);
        }

        let (staging, view) = self.staging(view)?;
        pool.transfer(lane, &staging, tokens.len(), stream, false)?;
        let spilled = spill && cache.spill_to_l2(&view, tokens, tokens.len())?;
        // L2 can grow its registered staging buffer, so recheck host headroom.
        if save_in_ram && (!spill || cache.prepare_memory(snapshot_bytes, capture_bytes)) {
            let snapshot = Qwen4Snapshot::capture_from_device(&view, tokens, cache.metadata(), None)?;
            cache.put(snapshot)?;
        }
        Ok(spilled)
    }

    pub fn restore(
        &self,
        pool: &mut Qwen4PagedKvPool,
        lane: usize,
        stream: &CudaStream,
        cache: &mut Qwen4PrefixCache,
        prompt: &[u32],
        drafter: Option<Qwen4DrafterStateView>,
    ) -> Result<Option<CacheReuse>, String> {
        let use_ = Qwen4CacheUse {
            min_trailing: 1,
            has_visual: false,
        };
        let l1 = cache.best(prompt, use_);
        let ram_rows = l1.map_or(0, |(_, rows)| rows);
        let disk = cache
            .ssd_tier()
            .and_then(|tier| tier.restore_staging_growth(prompt, false))
            .filter(|&(rows, _)| rows > ram_rows && rows < prompt.len());
        let disk = disk.map(|(rows, growth)| (rows, Some(growth)));
        let ram = l1.map(|(_, rows)| (rows, None));
        for (rows, disk_growth) in disk.into_iter().chain(ram) {
            let view = self.view(rows, drafter.clone());
            let payload = view.payload_bytes(rows);
            let staging_bytes = 2 * view.num_qsa * rows * KV_ROW_BYTES;
            let fits = match disk_growth {
                Some(growth) => cache.has_headroom(
                    staging_bytes + growth + payload + (prompt.len() + 3 * rows) * size_of::<u32>(),
                ),
                None => {
                    let scratch = payload + view.vocab_size * size_of::<f32>() + rows * size_of::<u32>();
                    cache.prepare_restore(l1.map(|(index, _)| index), staging_bytes + scratch)
                }
            };
            if !fits {
                continue;
            }
            let (staging, mut view) = self.staging(view)?;
            pool.reserve(lane, rows, stream)?;
            let from_ssd = disk_growth.is_some();
            let restored = if from_ssd {
                cache.restore_from_l2(&mut view, prompt, use_)?
            } else {
                Some(cache.restore_latest(&mut view)?)
            };
            let Some((tokens, got)) = restored else {
                return Ok(None);
            };
            if rows != got || tokens.as_slice() != &prompt[..rows] {
                return Err("cache restored an unexpected Qwen4 prefix".into());
            }
            pool.transfer(lane, &staging, rows, stream, true)?;
            return Ok(Some(CacheReuse {
                tokens: rows,
                from_ssd,
            }));
        }
        Ok(None)
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CacheReuse {
    pub tokens: usize,
    pub from_ssd: bool,
}

/// Model-side interface for a server adapter. CUDA adapters bind the paged
/// pool and fixed state at lane creation, then implement snapshot/restore
/// hooks that also publish the restored position to their engine.
pub trait Qwen4ServingLane: BareModelEngine + Send {
    fn start(&mut self) -> Result<(), String> {
        self.reset_caches()
    }
    fn release(&mut self) -> Result<(), String> {
        Ok(())
    }
    fn eos_ids(&self) -> &[u32];
    fn select_lora(
        &mut self,
        name: Option<&str>,
    ) -> Result<crate::lora::AdapterFingerprint, String> {
        match name {
            None => Ok(crate::lora::BASE_ADAPTER_FP),
            Some(other) => Err(format!("model_not_found: LoRA adapter {other:?} is not loaded")),
        }
    }
    fn restore_turn(
        &mut self,
        _cache: &mut Qwen4PrefixCache,
        _prompt: &[u32],
    ) -> Result<Option<CacheReuse>, String> {
        Ok(None)
    }
    fn store_turn(
        &mut self,
        _cache: &mut Qwen4PrefixCache,
        _tokens: &[u32],
    ) -> Result<bool, String> {
        Ok(false)
    }
    fn supports_suffix_lookup(&self) -> bool {
        false
    }
    fn draft_limit(&self) -> usize {
        0
    }
    fn draft(
        &mut self,
        _anchor: u32,
        _count: usize,
        _sampling: &SamplingParams,
        _rng: &mut Rng,
    ) -> Result<ServingDraft, String> {
        Ok(ServingDraft {
            tokens: Vec::new(),
            probabilities: Vec::new(),
        })
    }
    fn verify(&mut self, _tokens: &[u32]) -> Result<(), String> {
        Err("this Qwen4 lane does not expose speculative verification".into())
    }
    fn commit(&mut self, _count: usize) -> Result<(), String> {
        Err("this Qwen4 lane does not expose speculative commit".into())
    }
}

pub struct ServingDraft {
    /// Proposals only, in target vocabulary order of generation. Excludes the anchor.
    pub tokens: Vec<u32>,
    /// The distribution actually used to propose each token during sampled decoding.
    pub probabilities: Vec<Vec<f32>>,
}

/// Adapter for engines whose verify logits expose all contiguous rows. The
/// paged backend may embed and use this with its own turn-state hooks.
pub struct Qwen4SpecLane<E> {
    pub engine: E,
    pub drafter: Option<DFlash2Engine>,
    pending_taps: u64,
}

impl<E: SpecTargetEngine> Qwen4SpecLane<E> {
    pub fn new(
        engine: E,
        mut drafter: Option<DFlash2Engine>,
        shortlist: Option<&DraftShortlist>,
    ) -> Result<Self, String> {
        if let (Some(draft), Some(shortlist)) = (&mut drafter, shortlist) {
            draft.attach_shortlist(&engine, shortlist)?;
        }
        Ok(Self {
            engine,
            drafter,
            pending_taps: 0,
        })
    }
}

impl<E: SpecTargetEngine> BareModelEngine for Qwen4SpecLane<E> {
    fn model_type(&self) -> &'static str {
        self.engine.model_type()
    }
    fn eos_token_id(&self) -> u32 {
        self.engine.eos_token_id()
    }
    fn vocab_size(&self) -> usize {
        self.engine.vocab_size()
    }
    fn max_seq_len(&self) -> usize {
        self.engine.max_seq_len()
    }
    fn pos(&self) -> usize {
        self.engine.pos()
    }
    fn reset_caches(&mut self) -> Result<(), String> {
        self.engine.reset_caches()
    }
    fn prefix_reuse_len(&self, prompt: &[u32]) -> usize {
        self.engine.prefix_reuse_len(prompt)
    }
    fn prefill(&mut self, tokens: &[u32]) -> Result<u32, String> {
        if let Some(drafter) = &mut self.drafter {
            self.engine
                .prefill_with_taps(tokens, &mut |target, start, taps, count| {
                    drafter.commit_context(target, taps, start, count)
                })
        } else {
            self.engine.prefill(tokens)
        }
    }
    fn decode_step(&mut self, token: u32) -> Result<u32, String> {
        self.prefill(&[token])
    }
    fn logits(&self) -> &[f32] {
        self.engine.logits()
    }
}

impl<E: SpecTargetEngine + Send> Qwen4ServingLane for Qwen4SpecLane<E> {
    fn start(&mut self) -> Result<(), String> {
        self.engine.ctx().set_current().map_err(cuda_error)?;
        self.reset_caches()
    }

    fn eos_ids(&self) -> &[u32] {
        self.engine.eos_token_ids()
    }

    fn supports_suffix_lookup(&self) -> bool {
        true
    }

    fn draft_limit(&self) -> usize {
        self.drafter
            .as_ref()
            .map_or(0, |draft| draft.cfg.block_size.saturating_sub(1))
    }

    fn draft(
        &mut self,
        anchor: u32,
        count: usize,
        sampling: &SamplingParams,
        rng: &mut Rng,
    ) -> Result<ServingDraft, String> {
        let draft = self
            .drafter
            .as_mut()
            .ok_or("DFlash2 is unavailable for this lane")?;
        let pos = self.engine.pos();
        let (tokens, probabilities) = if sampling.is_greedy() {
            (
                draft.draft_block(&self.engine, anchor, pos, count)?,
                Vec::new(),
            )
        } else {
            draft.draft_block_sampled(&self.engine, anchor, pos, count, sampling, rng)?
        };
        if tokens.first() != Some(&anchor) {
            return Err("DFlash2 draft omitted its input anchor".into());
        }
        Ok(ServingDraft {
            tokens: tokens.into_iter().skip(1).collect(),
            probabilities,
        })
    }

    fn verify(&mut self, tokens: &[u32]) -> Result<(), String> {
        let (_, taps) = self.engine.verify_block_argmax(tokens)?;
        self.pending_taps = taps;
        Ok(())
    }

    fn commit(&mut self, count: usize) -> Result<(), String> {
        let start = self.engine.pos();
        self.engine.commit_verified(count)?;
        if let Some(draft) = &mut self.drafter {
            draft.commit_context(&self.engine, self.pending_taps, start, count)?;
        }
        Ok(())
    }
}

/// Ordered JSON strings can be passed directly from the server's WireChat.
pub struct Qwen4ServeRequest<'a> {
    pub id: &'a str,
    pub messages_json: &'a str,
    pub tools_json: Option<&'a str>,
    pub tool_choice: Option<&'a Value>,
    pub effort: &'a str,
    pub schema: Option<&'a Schema>,
    pub max_new_tokens: usize,
    pub sampling: SamplingParams,
    pub draft_steps: usize,
    pub suffix_lookup: bool,
    pub requested_adapter: Option<&'a str>,
}

#[derive(Debug)]
pub enum Qwen4ServingEvent {
    Start {
        prompt_tokens: usize,
        cached_tokens: usize,
    },
    Reasoning(String),
    Content(String),
    ToolCall {
        index: usize,
        id: String,
        name: String,
        arguments: String,
    },
}

type Emit<'a> = dyn FnMut(Qwen4ServingEvent) -> bool + Send + 'a;

pub struct Qwen4ServeJob<'a> {
    pub request: Qwen4ServeRequest<'a>,
    pub on_event: &'a mut Emit<'a>,
}

#[derive(Debug, Default)]
pub struct Qwen4ServingStats {
    pub prompt_tokens: usize,
    pub cached_tokens: usize,
    pub ssd_spilled: bool,
    pub ssd_restored: bool,
    pub completion_tokens: usize,
    pub token_ids: Vec<u32>,
    pub finish_reason: &'static str,
    pub ttft_ms: Option<f64>,
    pub decode_tok_s: Option<f64>,
    pub accept_rate_pct: Option<f64>,
    pub mean_k: Option<f64>,
}

pub struct Qwen4ServingBackend {
    lanes: Vec<Box<dyn Qwen4ServingLane>>,
    tokenizer: Qwen4Tokenizer,
    token_bytes: RawTokenBytes,
    vocabulary: TokenVocabulary,
    cache: Option<Mutex<Qwen4PrefixCache>>,
}

impl Qwen4ServingBackend {
    pub fn from_factory(
        model_dir: &Path,
        lanes: usize,
        cache: Option<Qwen4PrefixCache>,
        factory: impl FnMut(usize) -> Result<Box<dyn Qwen4ServingLane>, String>,
    ) -> Result<Self, String> {
        if !(1..=MAX_QWEN4_LANES).contains(&lanes) {
            return Err("Qwen4 requires 1..=8 lanes".into());
        }
        let tokenizer = Qwen4Tokenizer::from_dir(model_dir)?;
        let vocabulary = TokenVocabulary::from_dir(model_dir)?;
        let token_bytes = RawTokenBytes::from_dir(model_dir)?;
        let lanes = (0..lanes).map(factory).collect::<Result<_, _>>()?;
        Ok(Self {
            lanes,
            tokenizer,
            token_bytes,
            vocabulary,
            cache: cache.map(Mutex::new),
        })
    }

    pub fn lane_count(&self) -> usize {
        self.lanes.len()
    }

    /// Called from a dependency-free server worker's startup hook.
    pub fn pin_worker_to_performance_cores() {
        let _ = bare_runtime::affinity::pin_current_thread_to_p_cores();
    }

    pub fn count_tokens(&self, request: &Qwen4ServeRequest<'_>) -> Result<usize, String> {
        Ok(prompt_plan(&self.tokenizer, request)?.tokens.len())
    }

    /// Each worker owns one target lane for the duration of its request.
    /// Event callbacks can end their lane without signalling any other worker.
    pub fn serve_batch(
        &mut self,
        jobs: Vec<Qwen4ServeJob<'_>>,
    ) -> Result<Vec<Result<Qwen4ServingStats, String>>, String> {
        if jobs.len() > self.lanes.len() {
            return Err("Qwen4 batch exceeds configured lanes".into());
        }
        let tokenizer = &self.tokenizer;
        let vocabulary = &self.vocabulary;
        let token_bytes = &self.token_bytes;
        let cache = self.cache.as_ref();
        Ok(std::thread::scope(|scope| {
            let workers: Vec<_> = self
                .lanes
                .iter_mut()
                .zip(jobs)
                .map(|(lane, job)| {
                    scope.spawn(move || {
                        Self::pin_worker_to_performance_cores();
                        let started = Instant::now();
                        let plan = prompt_plan(tokenizer, &job.request)?;
                        let mut sampler = job
                            .request
                            .schema
                            .map(|schema| {
                                StructuredSampler::for_qwen4(
                                    schema,
                                    vocabulary,
                                    job.request.effort,
                                    job.request.sampling.seed,
                                )
                            })
                            .transpose()?;
                        let mut writer = StreamWriter::new(
                            tokenizer,
                            token_bytes,
                            &plan.tools,
                            job.request.id,
                            job.request.effort != "off",
                        );
                        let mut decode_error = None;
                        let mut emit = |delta| match delta {
                            TokenEvent::Start {
                                prompt_tokens,
                                cached_tokens,
                            } => (job.on_event)(Qwen4ServingEvent::Start {
                                prompt_tokens,
                                cached_tokens,
                            }),
                            TokenEvent::Structured(event) => match event {
                                StructuredEvent::Reasoning(text) if !text.is_empty() => {
                                    (job.on_event)(Qwen4ServingEvent::Reasoning(text))
                                }
                                StructuredEvent::Content(text) if !text.is_empty() => {
                                    (job.on_event)(Qwen4ServingEvent::Content(text))
                                }
                                _ => true,
                            },
                            TokenEvent::Token(id) => match writer.token(id, job.on_event) {
                                Ok(accepted) => accepted,
                                Err(error) => {
                                    decode_error = Some(error);
                                    false
                                }
                            },
                        };
                        let mut result = run_lane(
                            lane.as_mut(),
                            &plan,
                            &job.request,
                            cache,
                            sampler.as_mut(),
                            started,
                            &mut emit,
                        )?;
                        if let Some(error) = decode_error {
                            return Err(error);
                        }
                        if result.finish_reason != "cancelled" {
                            writer.finish(job.on_event)?;
                        }
                        if writer.has_tools && result.finish_reason != "cancelled" {
                            result.finish_reason = "tool_calls";
                        } else if plan.tools_required && result.finish_reason != "cancelled" {
                            return Err("Qwen4 finished without the requested tool call".into());
                        }
                        Ok(result)
                    })
                })
                .collect();
            workers
                .into_iter()
                .map(|worker| {
                    worker
                        .join()
                        .unwrap_or_else(|_| Err("Qwen4 lane panicked".into()))
                })
                .collect()
        }))
    }
}

struct PromptPlan {
    tokens: Vec<u32>,
    boundaries: Vec<usize>,
    tools: Vec<Value>,
    tools_required: bool,
}

fn prompt_plan(
    tokenizer: &Qwen4Tokenizer,
    request: &Qwen4ServeRequest<'_>,
) -> Result<PromptPlan, String> {
    let messages: Vec<ChatValue> =
        serde_json::from_str(request.messages_json).map_err(|e| e.to_string())?;
    let (mut ordered, mut tools) = if let Some(raw) = request.tools_json {
        let parsed: Vec<ChatValue> = serde_json::from_str(raw).map_err(|e| e.to_string())?;
        let schemas: Vec<Value> = serde_json::from_str(raw).map_err(|e| e.to_string())?;
        (parsed, schemas)
    } else {
        (Vec::new(), Vec::new())
    };
    let mut tools_required = false;
    match request.tool_choice {
        Some(choice) if choice == "none" => {
            ordered.clear();
            tools.clear();
        }
        Some(choice) if choice == "required" => {
            tools_required = true;
        }
        Some(choice) if choice.is_object() => {
            let name = choice["function"]["name"]
                .as_str()
                .ok_or("missing chosen tool name")?;
            let index = tools
                .iter()
                .position(|tool| tool["function"]["name"] == name)
                .ok_or("tool_choice names an undeclared tool")?;
            let selected = ordered.swap_remove(index);
            let schema = tools.swap_remove(index);
            ordered = vec![selected];
            tools = vec![schema];
            tools_required = true;
        }
        _ => {}
    }
    if tools_required && tools.is_empty() {
        return Err("required tool_choice needs tools".into());
    }
    let options = ChatOptions {
        add_generation_prompt: true,
        reasoning_effort: Some(request.effort),
        ..Default::default()
    };
    let encoder = Qwen4ChatEncoder::new(tokenizer);
    let (history, boundaries) =
        encoder.render_history_tokens(&messages, Some(&ordered), options)?;
    let tokens = encoder.render_tokens(&messages, Some(&ordered), options)?;
    if !tokens.starts_with(&history) {
        return Err("Qwen4 chat history is not a prompt prefix".into());
    }
    Ok(PromptPlan {
        tokens,
        boundaries,
        tools,
        tools_required,
    })
}

struct RawTokenBytes(Vec<Vec<u8>>);

impl RawTokenBytes {
    fn from_dir(dir: &Path) -> Result<Self, String> {
        use tokenizers::Model;
        let compat = dir.join("tokenizer-compat/tokenizer.json");
        let path = if compat.is_file() {
            compat
        } else {
            dir.join("tokenizer.json")
        };
        let tokenizer =
            tokenizers::Tokenizer::from_file(path).map_err(|error| error.to_string())?;
        let alphabet = crate::tokenizer::byte_level_alphabet();
        let mut bytes = vec![Vec::new(); 248_044];
        for (piece, id) in tokenizer.get_model().get_vocab() {
            if let Some(row) = bytes.get_mut(id as usize) {
                for c in piece.chars() {
                    row.push(
                        *alphabet
                            .get(&c)
                            .ok_or("invalid Qwen4 ByteLevel vocabulary")?,
                    );
                }
            }
        }
        Ok(Self(bytes))
    }
}

struct StreamWriter<'a> {
    tokenizer: &'a Qwen4Tokenizer,
    raw: &'a RawTokenBytes,
    parser: Qwen4StreamParser<'a>,
    pending: Vec<u8>,
    has_tools: bool,
}

impl<'a> StreamWriter<'a> {
    fn new(
        tokenizer: &'a Qwen4Tokenizer,
        raw: &'a RawTokenBytes,
        tools: &'a [Value],
        id: &str,
        thinking: bool,
    ) -> Self {
        Self {
            tokenizer,
            raw,
            parser: Qwen4StreamParser::new(tools, format!("call_{id}"), thinking),
            pending: Vec::new(),
            has_tools: false,
        }
    }

    fn token(&mut self, token: u32, emit: &mut Emit<'_>) -> Result<bool, String> {
        let text = if let Some(raw) = self.raw.0.get(token as usize) {
            self.pending.extend_from_slice(raw);
            let mut bytes = self.pending.as_slice();
            let mut text = String::new();
            loop {
                match std::str::from_utf8(bytes) {
                    Ok(valid) => {
                        text.push_str(valid);
                        self.pending.clear();
                        break;
                    }
                    Err(error) => {
                        let valid = error.valid_up_to();
                        text.push_str(
                            std::str::from_utf8(&bytes[..valid]).map_err(|e| e.to_string())?,
                        );
                        bytes = &bytes[valid..];
                        if let Some(invalid) = error.error_len() {
                            text.push('\u{fffd}');
                            bytes = &bytes[invalid..];
                        } else {
                            self.pending = bytes.to_vec();
                            break;
                        }
                    }
                }
            }
            text
        } else {
            let mut text = String::from_utf8_lossy(&std::mem::take(&mut self.pending)).into_owned();
            text.push_str(&self.tokenizer.decode(&[token])?);
            text
        };
        let events = self.parser.push(&text);
        Ok(self.events(events, emit))
    }

    fn finish(&mut self, emit: &mut Emit<'_>) -> Result<(), String> {
        if !self.pending.is_empty() {
            let tail = std::mem::take(&mut self.pending);
            let events = self.parser.push(&String::from_utf8_lossy(&tail));
            if !self.events(events, emit) {
                return Ok(());
            }
        }
        let events = self.parser.finish();
        self.events(events, emit);
        Ok(())
    }

    fn events(&mut self, events: Vec<Qwen4StreamEvent>, emit: &mut Emit<'_>) -> bool {
        for event in events {
            let event = match event {
                Qwen4StreamEvent::Reasoning(text) => Qwen4ServingEvent::Reasoning(text),
                Qwen4StreamEvent::Content(text) => Qwen4ServingEvent::Content(text),
                Qwen4StreamEvent::ToolCall {
                    index,
                    id,
                    name,
                    arguments,
                } => {
                    self.has_tools = true;
                    Qwen4ServingEvent::ToolCall {
                        index,
                        id,
                        name,
                        arguments,
                    }
                }
            };
            if !emit(event) {
                return false;
            }
        }
        true
    }
}

enum TokenEvent {
    Start {
        prompt_tokens: usize,
        cached_tokens: usize,
    },
    Structured(StructuredEvent),
    Token(u32),
}

#[allow(clippy::too_many_arguments)]
fn run_lane(
    lane: &mut dyn Qwen4ServingLane,
    plan: &PromptPlan,
    request: &Qwen4ServeRequest<'_>,
    cache: Option<&Mutex<Qwen4PrefixCache>>,
    sampler: Option<&mut StructuredSampler<'_>>,
    started: Instant,
    emit: &mut dyn FnMut(TokenEvent) -> bool,
) -> Result<Qwen4ServingStats, String> {
    // Activate this request's adapter on its own lane before any state is restored or
    // computed; an unknown adapter fails the request without touching the lane.
    let adapter = lane.select_lora(request.requested_adapter)?;
    let result = lane
        .start()
        .and_then(|()| run_active_lane(lane, plan, request, adapter, cache, sampler, started, emit));
    let release = lane.release();
    match (result, release) {
        (Ok(stats), Ok(())) => Ok(stats),
        (Err(error), _) | (_, Err(error)) => Err(error),
    }
}

struct Selection<'a, 'schema> {
    sampler: Option<&'a mut StructuredSampler<'schema>>,
    sampling: &'a SamplingParams,
    rng: Rng,
    eos: Vec<u32>,
}

impl Selection<'_, '_> {
    fn select(
        &mut self,
        logits: &[f32],
        vocab: usize,
        proposal: Option<(u32, &[f32])>,
    ) -> Result<u32, String> {
        if logits.len() != vocab {
            return Err("Qwen4 lane returned invalid logit width".into());
        }
        if self.sampling.is_greedy() {
            return match &mut self.sampler {
                Some(sampler) => sampler.next(logits, vocab, self.sampling),
                None => Ok(crate::engine::argmax_f32(logits) as u32),
            };
        }
        let p = match &mut self.sampler {
            Some(sampler) => sampler.probabilities(logits, vocab, self.sampling)?,
            None => logits_to_probs(
                logits,
                vocab,
                self.sampling.temperature,
                self.sampling.top_p,
            ),
        };
        Ok(match proposal {
            Some((candidate, q)) => {
                let index = candidate as usize;
                if q.len() != p.len() || index >= q.len() || q[index] <= 0.0 {
                    return Err("Qwen4 drafter returned an invalid proposal distribution".into());
                }
                if self.rng.next_f32() * q[index] < p[index] {
                    candidate
                } else {
                    sample_residual(&p, q, &mut self.rng)
                }
            }
            None => sample_from_probs(&p, &mut self.rng),
        })
    }

    fn event(&mut self, token: u32) -> Result<Option<TokenEvent>, String> {
        if let Some(sampler) = &mut self.sampler {
            return Ok(Some(TokenEvent::Structured(sampler.accept(token)?)));
        }
        Ok((!self.eos.contains(&token)).then_some(TokenEvent::Token(token)))
    }
}

#[allow(clippy::too_many_arguments)]
fn run_active_lane(
    lane: &mut dyn Qwen4ServingLane,
    plan: &PromptPlan,
    request: &Qwen4ServeRequest<'_>,
    adapter: crate::lora::AdapterFingerprint,
    cache: Option<&Mutex<Qwen4PrefixCache>>,
    sampler: Option<&mut StructuredSampler<'_>>,
    started: Instant,
    emit: &mut dyn FnMut(TokenEvent) -> bool,
) -> Result<Qwen4ServingStats, String> {
    let prompt = &plan.tokens;
    if prompt.is_empty() || prompt.len() > lane.max_seq_len() {
        return Err("Qwen4 prompt exceeds lane context or is empty".into());
    }
    let mut stats = Qwen4ServingStats {
        prompt_tokens: prompt.len(),
        finish_reason: "length",
        ..Default::default()
    };
    let reuse = if let Some(cache) = cache {
        let mut cache = cache
            .lock()
            .map_err(|_| "Qwen4 prefix cache is unavailable")?;
        // Lanes running other adapters share this cache: scope it to this lane's adapter
        // inside the same critical section as the lookup.
        cache.set_active_adapter(adapter, request.requested_adapter);
        match lane.restore_turn(&mut cache, prompt) {
            Ok(reuse) => reuse,
            Err(error) => {
                eprintln!("Qwen4 prefix restore failed: {error}");
                lane.start()?;
                None
            }
        }
    } else {
        None
    };
    if let Some(reuse) = reuse {
        if reuse.tokens >= prompt.len() || lane.pos() != reuse.tokens {
            return Err("Qwen4 cache restore did not leave a trailing token".into());
        }
        stats.cached_tokens = reuse.tokens;
        stats.ssd_restored = reuse.from_ssd;
    }
    if !emit(TokenEvent::Start {
        prompt_tokens: prompt.len(),
        cached_tokens: stats.cached_tokens,
    }) {
        stats.finish_reason = "cancelled";
        return Ok(stats);
    }
    let start = stats.cached_tokens;
    if let Some((cache, &boundary)) = cache
        .zip(plan.boundaries.last())
        .filter(|(_, end)| **end > start && **end < prompt.len())
    {
        lane.prefill(&prompt[start..boundary])?;
        let mut cache = cache
            .lock()
            .map_err(|_| "Qwen4 prefix cache is unavailable")?;
        // Re-scope under the lock: another lane may have switched the shared cache since.
        cache.set_active_adapter(adapter, request.requested_adapter);
        match lane.store_turn(&mut cache, &prompt[..boundary]) {
            Ok(spilled) => stats.ssd_spilled = spilled,
            Err(error) => eprintln!("Qwen4 prefix store failed: {error}"),
        }
        lane.prefill(&prompt[boundary..])?;
    } else {
        lane.prefill(&prompt[start..])?;
    }

    let limit = request
        .max_new_tokens
        .min(lane.max_seq_len() - prompt.len());
    if limit == 0 {
        return Ok(stats);
    }
    let vocab = lane.vocab_size();
    let mut selection = Selection {
        sampler,
        sampling: &request.sampling,
        rng: Rng::from_seed(request.sampling.seed),
        eos: lane.eos_ids().to_vec(),
    };
    let mut rng = Rng::from_seed(request.sampling.seed.map(|seed| seed ^ 0x9e3779b97f4a7c15));
    let mut lookup =
        (request.suffix_lookup && request.sampling.is_greedy() && lane.supports_suffix_lookup())
            .then(|| SuffixLookup::new(prompt));
    let mut controller = crate::dspark::DraftLenController::new(request.draft_steps);
    let mut examined = 0;
    let mut accepted = 0;
    let mut proposed = 0;
    let mut spec_steps = 0;
    let first = selection.select(lane.logits(), vocab, None)?;
    let first_at = Instant::now();
    stats.ttft_ms = Some(first_at.duration_since(started).as_secs_f64() * 1_000.);
    let mut anchor = first;

    let mut emit_token = |selection: &mut Selection<'_, '_>,
                          stats: &mut Qwen4ServingStats,
                          id|
     -> Result<bool, String> {
        stats.completion_tokens += 1;
        stats.token_ids.push(id);
        if let Some(event) = selection.event(id)? {
            if !emit(event) {
                stats.finish_reason = "cancelled";
                return Ok(false);
            }
        }
        if selection.eos.contains(&id) {
            stats.finish_reason = "stop";
            return Ok(false);
        }
        Ok(stats.completion_tokens < limit)
    };
    let mut running = emit_token(&mut selection, &mut stats, first)?;
    if let Some(lookup) = &mut lookup {
        lookup.push_tokens(&[first]);
    }
    while running {
        let remaining = limit - stats.completion_tokens;
        let max_draft = (VERIFY_ROWS - 1).min(remaining - 1);
        let wanted = controller.current().min(lane.draft_limit()).min(max_draft);
        let local = if max_draft == 0 {
            None
        } else {
            lookup
                .as_ref()
                .and_then(|index| {
                    index
                        .propose_skip_drafter(max_draft)
                        .or_else(|| index.propose(max_draft))
                })
                .filter(|proposal| proposal.len() > wanted)
        };
        let from_lookup = local.is_some();
        let draft = if let Some(tokens) = local {
            ServingDraft {
                tokens: tokens.to_vec(),
                probabilities: Vec::new(),
            }
        } else if wanted > 0 {
            lane.draft(anchor, wanted, &request.sampling, &mut rng)?
        } else {
            ServingDraft {
                tokens: Vec::new(),
                probabilities: Vec::new(),
            }
        };
        if draft.tokens.is_empty() {
            lane.decode_step(anchor)?;
            anchor = selection.select(lane.logits(), vocab, None)?;
            running = emit_token(&mut selection, &mut stats, anchor)?;
            if let Some(lookup) = &mut lookup {
                lookup.push_tokens(&[anchor]);
            }
            continue;
        }
        if draft.tokens.len() > max_draft
            || (!request.sampling.is_greedy() && draft.probabilities.len() != draft.tokens.len())
        {
            return Err(
                "Qwen4 drafter exceeded the verify budget or omitted proposal probabilities".into(),
            );
        }
        let inputs: Vec<_> = std::iter::once(anchor)
            .chain(draft.tokens.iter().copied())
            .collect();
        lane.verify(&inputs)?;
        let logits = lane.logits();
        if logits.len() != inputs.len() * vocab {
            return Err(
                "Qwen4 verify logits must contain one full target distribution per row".into(),
            );
        }
        let mut produced = Vec::with_capacity(inputs.len());
        let mut matched = 0;
        let mut tested = 0;
        for (row, values) in logits.chunks_exact(vocab).enumerate() {
            let candidate = draft.tokens.get(row).copied();
            let proposal = candidate.zip(draft.probabilities.get(row).map(Vec::as_slice));
            let id = selection.select(values, vocab, proposal)?;
            if candidate.is_some() {
                tested += 1;
            }
            if candidate == Some(id) {
                matched += 1;
            }
            produced.push(id);
            running = emit_token(&mut selection, &mut stats, id)?;
            if !running || candidate != Some(id) {
                break;
            }
        }
        lane.commit(produced.len())?;
        if let Some(lookup) = &mut lookup {
            lookup.push_tokens(&produced);
            if from_lookup {
                lookup.observe(matched, tested);
            }
        }
        if !from_lookup {
            proposed += draft.tokens.len();
            spec_steps += 1;
            examined += tested;
            accepted += matched;
            controller.observe(matched, tested);
        }
        anchor = *produced.last().ok_or("Qwen4 verify produced no tokens")?;
    }
    let decode = first_at.elapsed().as_secs_f64();
    if stats.completion_tokens > 1 && decode > 0.0 {
        stats.decode_tok_s = Some((stats.completion_tokens - 1) as f64 / decode);
    }
    if examined > 0 {
        stats.accept_rate_pct = Some(100.0 * accepted as f64 / examined as f64);
    }
    if spec_steps > 0 {
        stats.mean_k = Some(proposed as f64 / spec_steps as f64);
    }
    Ok(stats)
}

/// Binding contract for the CUDA backend. The physical page table and fixed
/// allocations stay at the same addresses until the lane is dropped.
pub trait Qwen4PagedEngine: SpecTargetEngine + Send {
    fn bind_serving_state(
        &mut self,
        state: Qwen4DeviceStateView,
        qsa: Vec<QsaCache>,
    ) -> Result<(), String>;
    fn publish_restored_prefix(&mut self, tokens: &[u32]) -> Result<(), String>;
    /// Activates a loaded LoRA adapter for this lane's engine (`None` = base model).
    fn select_lora(&mut self, name: Option<&str>) -> Result<crate::lora::AdapterFingerprint, String> {
        match name {
            None => Ok(crate::lora::BASE_ADAPTER_FP),
            Some(other) => Err(format!("model_not_found: LoRA adapter {other:?} is not loaded")),
        }
    }
}

/// Wires reservation, rollback, snapshots, and draft-ring persistence around
/// one engine. All instances in a serving pool share the same physical pages.
pub struct Qwen4PagedLane<E> {
    inner: Qwen4SpecLane<E>,
    state: Qwen4LaneState,
    pool: std::sync::Arc<Mutex<Qwen4PagedKvPool>>,
    slot: usize,
}

impl<E: Qwen4PagedEngine> Qwen4PagedLane<E> {
    pub fn new(
        mut inner: Qwen4SpecLane<E>,
        config: &Qwen4Config,
        pool: std::sync::Arc<Mutex<Qwen4PagedKvPool>>,
        slot: usize,
    ) -> Result<Self, String> {
        inner.engine.ctx().set_current().map_err(cuda_error)?;
        let capacity = inner.max_seq_len();
        let state = Qwen4LaneState::new(config, capacity)?;
        let qsa = {
            let pool = pool.lock().map_err(|_| "Qwen4 KV pool is unavailable")?;
            if capacity > pool.max_seq_len
                || pool.layers.len() != config.full_attention_layers().len()
            {
                return Err("Qwen4 lane differs from its KV pool".into());
            }
            (0..pool.layers.len())
                .map(|layer| {
                    pool.qsa_cache(slot, layer)
                        .ok_or_else(|| "invalid Qwen4 KV slot".to_owned())
                })
                .collect::<Result<_, _>>()?
        };
        inner.engine.bind_serving_state(state.view(0, None), qsa)?;
        Ok(Self {
            inner,
            state,
            pool,
            slot,
        })
    }

    fn reserve(&self, rows: usize) -> Result<(), String> {
        self.pool
            .lock()
            .map_err(|_| "Qwen4 KV pool is unavailable")?
            .reserve(self.slot, rows, self.inner.engine.stream())
    }

    fn trim(&self, rows: usize) -> Result<(), String> {
        self.pool
            .lock()
            .map_err(|_| "Qwen4 KV pool is unavailable")?
            .truncate(self.slot, rows, self.inner.engine.stream())
    }

    fn ring_view(&self) -> Option<Qwen4DrafterStateView> {
        let draft = self.inner.drafter.as_ref()?;
        let ring_len = draft.ctx_ring_len();
        let (mut k_ptrs, mut v_ptrs) = (Vec::new(), Vec::new());
        for &[(k, _), (v, _)] in draft.ssd_ctx_regions(ring_len, ring_len).as_chunks::<2>().0 {
            k_ptrs.push(k);
            v_ptrs.push(v);
        }
        Some(Qwen4DrafterStateView {
            k_ptrs,
            v_ptrs,
            ring_len,
            row_bytes: draft.cfg.num_key_value_heads * draft.cfg.head_dim * 2,
        })
    }
}

impl<E: Qwen4PagedEngine> BareModelEngine for Qwen4PagedLane<E> {
    fn model_type(&self) -> &'static str {
        self.inner.model_type()
    }
    fn eos_token_id(&self) -> u32 {
        self.inner.eos_token_id()
    }
    fn vocab_size(&self) -> usize {
        self.inner.vocab_size()
    }
    fn max_seq_len(&self) -> usize {
        self.inner.max_seq_len()
    }
    fn pos(&self) -> usize {
        self.inner.pos()
    }
    fn reset_caches(&mut self) -> Result<(), String> {
        self.inner.start()?;
        self.trim(0)?;
        self.state.reset(self.inner.engine.stream())?;
        if let Some(ring) = self.ring_view() {
            let zeroes = vec![0; ring.ring_len * ring.row_bytes];
            for pointer in ring.k_ptrs.into_iter().chain(ring.v_ptrs) {
                bare_cuda::copy_to_device_sync(pointer, &zeroes).map_err(cuda_error)?;
            }
        }
        Ok(())
    }
    fn prefix_reuse_len(&self, prompt: &[u32]) -> usize {
        self.inner.prefix_reuse_len(prompt)
    }
    fn prefill(&mut self, tokens: &[u32]) -> Result<u32, String> {
        // Allocate only the next tile. Oversized prefill slices can be many
        // QSA pages and would otherwise hold them before the backend uses them.
        let mut last = None;
        for chunk in tokens.chunks(crate::engine::MAX_PREFILL_B) {
            self.reserve(self.pos() + chunk.len())?;
            last = Some(self.inner.prefill(chunk)?);
        }
        last.ok_or_else(|| "Qwen4 prefill requires a nonempty suffix".into())
    }
    fn decode_step(&mut self, token: u32) -> Result<u32, String> {
        self.reserve(self.pos() + 1)?;
        self.inner.decode_step(token)
    }
    fn logits(&self) -> &[f32] {
        self.inner.logits()
    }
}

impl<E: Qwen4PagedEngine> Qwen4ServingLane for Qwen4PagedLane<E> {
    fn release(&mut self) -> Result<(), String> {
        self.trim(0)
    }
    fn eos_ids(&self) -> &[u32] {
        self.inner.eos_ids()
    }
    fn select_lora(&mut self, name: Option<&str>) -> Result<crate::lora::AdapterFingerprint, String> {
        Qwen4PagedEngine::select_lora(&mut self.inner.engine, name)
    }

    fn restore_turn(
        &mut self,
        cache: &mut Qwen4PrefixCache,
        prompt: &[u32],
    ) -> Result<Option<CacheReuse>, String> {
        let drafter = self.ring_view();
        let mut pool = self
            .pool
            .lock()
            .map_err(|_| "Qwen4 KV pool is unavailable")?;
        let restored = self.state.restore(
            &mut pool,
            self.slot,
            self.inner.engine.stream(),
            cache,
            prompt,
            drafter,
        )?;
        if let Some(hit) = restored {
            self.inner
                .engine
                .publish_restored_prefix(&prompt[..hit.tokens])?;
        }
        Ok(restored)
    }

    fn store_turn(&mut self, cache: &mut Qwen4PrefixCache, tokens: &[u32]) -> Result<bool, String> {
        let pool = self
            .pool
            .lock()
            .map_err(|_| "Qwen4 KV pool is unavailable")?;
        self.state.store(
            &pool,
            self.slot,
            self.inner.engine.stream(),
            cache,
            tokens,
            self.ring_view(),
        )
    }

    fn supports_suffix_lookup(&self) -> bool {
        true
    }

    fn draft_limit(&self) -> usize {
        self.inner.draft_limit()
    }

    fn draft(
        &mut self,
        anchor: u32,
        count: usize,
        sampling: &SamplingParams,
        rng: &mut Rng,
    ) -> Result<ServingDraft, String> {
        self.inner.draft(anchor, count, sampling, rng)
    }

    fn verify(&mut self, tokens: &[u32]) -> Result<(), String> {
        self.reserve(self.pos() + tokens.len())?;
        self.inner.verify(tokens)
    }

    fn commit(&mut self, count: usize) -> Result<(), String> {
        self.inner.commit(count)?;
        self.trim(self.pos())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::prefix_cache::ssd_cache::{SsdCacheConfig, SsdPrefixTier};
    use crate::qwen4_cache::Qwen4CacheMetadata;
    use crate::qwen4_protocol::{EOS_TOKEN_IDS, THINK_CLOSE_ID};
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicUsize, Ordering};

    struct Scratch(PathBuf);
    impl Scratch {
        fn new() -> Self {
            static NEXT: AtomicUsize = AtomicUsize::new(0);
            loop {
                let path = std::env::temp_dir().join(format!(
                    "bare-qwen4-batch-{}-{}",
                    std::process::id(),
                    NEXT.fetch_add(1, Ordering::Relaxed)
                ));
                match std::fs::create_dir(&path) {
                    Ok(()) => return Self(path),
                    Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {}
                    Err(e) => panic!("{e}"),
                }
            }
        }
    }
    impl Drop for Scratch {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    fn cache_metadata() -> Qwen4CacheMetadata {
        Qwen4CacheMetadata {
            checkpoint_fingerprint: [17; 16],
            fp8_dense: false,
            w4a4_experts: false,
            tap_layer_ids: vec![1],
            tap_mode: 0,
        }
    }

    #[test]
    fn qwen4_batch_slots_are_atomic_and_reused_without_aliasing() {
        let mut slots = PageSlots::new(6, 4, 4);
        assert_eq!(slots.free.len(), 6);
        slots.reserve(0, 3).unwrap();
        slots.reserve(1, 1).unwrap();
        assert!(slots.reserve(2, 3).is_err());
        assert!(slots.lanes[2].is_empty());
        assert!(slots.reserve(0, 5).is_err());
        slots.truncate(0, 1);
        slots.reserve(2, 4).unwrap();
        assert_eq!(slots.free.len(), 0);
        let mut allocated: Vec<_> = slots.lanes.into_iter().flatten().collect();
        allocated.sort_unstable();
        assert_eq!(allocated, [0, 1, 2, 3, 4, 5]);
    }

    #[test]
    fn qwen4_batch_gpu_reuses_pages_and_restores_l1_and_cold_l2() {
        let Ok(device) = bare_cuda::CudaDevice::get(0) else {
            return;
        };
        let _ctx = bare_cuda::CudaContext::primary(&device).unwrap();
        let stream = CudaStream::new().unwrap();
        let model_dir = Path::new("/tmp/qwen4-synth");
        if !model_dir.join("config.json").is_file() {
            return;
        }
        let config = Qwen4Config::from_dir(model_dir).unwrap();
        let layers = config.full_attention_layers().len();
        let mut pp = Qwen4PagedKvPool::new(layers, 4, 64, 2, 192).unwrap();
        assert_eq!(pp.free_pages(), 4);
        pp.reserve(0, 65, &stream).unwrap();
        pp.reserve(1, 64, &stream).unwrap();
        assert_eq!(pp.free_pages(), 1);
        for slot in 0..2 {
            let qsa = pp.qsa_cache(slot, 0).unwrap();
            assert_eq!(qsa.page_size, 64);
            let mut physical = [0u8; 4];
            bare_cuda::copy_from_device_sync(&mut physical, qsa.block_table).unwrap();
            assert_eq!(i32::from_ne_bytes(physical), (slot * 2) as i32);
        }
        let mut state = Qwen4LaneState::new(&config, 192).unwrap();
        state.reset(&stream).unwrap();
        let (logical, _) = state.staging(state.view(65, None)).unwrap();
        let wanted: Vec<_> = (0..65 * KV_ROW_BYTES)
            .map(|i| (i / 35 % 251) as u8)
            .collect();
        for layer in &logical {
            bare_cuda::copy_to_device_sync(layer.k.as_device_ptr(), &wanted).unwrap();
            bare_cuda::copy_to_device_sync(layer.v.as_device_ptr(), &wanted).unwrap();
        }
        pp.transfer(0, &logical, 65, &stream, true).unwrap();
        let dir = Scratch::new();
        let metadata = cache_metadata();
        let l2_config = SsdCacheConfig::new(&dir.0, 64 << 20);
        let mut cache = Qwen4PrefixCache::new(
            64 << 20,
            metadata.clone(),
            Some(SsdPrefixTier::open(l2_config.clone(), metadata.fingerprint()).unwrap()),
        )
        .unwrap();
        let prefix: Vec<_> = (0..65).collect();
        assert!(state
            .store(&pp, 0, &stream, &mut cache, &prefix, None)
            .unwrap());
        pp.truncate(0, 0, &stream).unwrap();
        let mut other = Qwen4LaneState::new(&config, 192).unwrap();
        other.reset(&stream).unwrap();
        assert!(other
            .restore(&mut pp, 1, &stream, &mut cache, &prefix, None)
            .unwrap()
            .is_none());
        let mut prompt = prefix;
        prompt.push(70);
        let from_l1 = other
            .restore(&mut pp, 1, &stream, &mut cache, &prompt, None)
            .unwrap()
            .unwrap();
        assert_eq!(
            from_l1,
            CacheReuse {
                tokens: 65,
                from_ssd: false
            }
        );
        let mut cold = Qwen4PrefixCache::new(
            0,
            metadata.clone(),
            Some(SsdPrefixTier::open(l2_config, metadata.fingerprint()).unwrap()),
        )
        .unwrap();
        pp.truncate(1, 0, &stream).unwrap();
        let from_l2 = other
            .restore(&mut pp, 0, &stream, &mut cold, &prompt, None)
            .unwrap()
            .unwrap();
        assert_eq!(
            from_l2,
            CacheReuse {
                tokens: 65,
                from_ssd: true
            }
        );
        let (buffers, _) = other.staging(other.view(65, None)).unwrap();
        pp.transfer(0, &buffers, 65, &stream, false).unwrap();
        for layer in &buffers {
            for pointer in [&layer.k, &layer.v] {
                let mut got = vec![0; wanted.len()];
                bare_cuda::copy_from_device_sync(&mut got, pointer.as_device_ptr()).unwrap();
                assert_eq!(got, wanted);
            }
        }
        pp.truncate(0, 0, &stream).unwrap();
        assert_eq!(pp.free_pages(), 4);
    }

    /// A local ByteLevel fixture with the same ID ranges and control tokens as
    /// Qwen4. It exercises the serving tokenizer without accessing weights.
    fn tokenizer_fixture(dir: &Path) {
        use serde_json::json;
        let mut vocab = serde_json::Map::new();
        for (&character, &byte) in crate::tokenizer::byte_level_alphabet() {
            vocab.insert(character.to_string(), json!(byte));
        }
        for id in 256..248_044 {
            vocab.insert(format!("unused{id:06}"), json!(id));
        }
        let controls = [
            (248044, "<|endoftext|>"),
            (248045, "<|im_start|>"),
            (248046, "<|im_end|>"),
            (248058, "<tool_call>"),
            (248059, "</tool_call>"),
            (248068, "<think>"),
            (248069, "</think>"),
        ];
        let named: std::collections::HashMap<_, _> = controls.into_iter().collect();
        let added: Vec<_> = (248044..=248069)
            .map(|id| json!({"id":id, "content":named.get(&id).map_or_else(|| format!("<|reserved_token_{id}|>"), |name| (*name).into()),
                "special":true,"single_word":false,"lstrip":false,"rstrip":false,"normalized":false}))
            .collect();
        let json = json!({
            "added_tokens":added,"model":{"type":"BPE","vocab":vocab,"merges":[],"ignore_merges":true},
            "pre_tokenizer":{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":false,"use_regex":false},
            "decoder":{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":false,"use_regex":false}
        });
        serde_json::to_writer(
            std::fs::File::create(dir.join("tokenizer.json")).unwrap(),
            &json,
        )
        .unwrap();
    }

    struct ScriptLane {
        pos: usize,
        input_len: usize,
        generated: Vec<u32>,
        logits: Vec<f32>,
        previous: std::sync::Arc<Mutex<Vec<u32>>>,
    }

    impl BareModelEngine for ScriptLane {
        fn model_type(&self) -> &'static str {
            "qwen4_moe"
        }
        fn eos_token_id(&self) -> u32 {
            EOS_TOKEN_IDS[0]
        }
        fn vocab_size(&self) -> usize {
            248_320
        }
        fn max_seq_len(&self) -> usize {
            4096
        }
        fn pos(&self) -> usize {
            self.pos
        }
        fn reset_caches(&mut self) -> Result<(), String> {
            self.pos = 0;
            Ok(())
        }
        fn prefix_reuse_len(&self, _: &[u32]) -> usize {
            0
        }
        fn prefill(&mut self, tokens: &[u32]) -> Result<u32, String> {
            self.pos += tokens.len();
            let index = self.pos.saturating_sub(self.input_len);
            let token = self
                .generated
                .get(index)
                .copied()
                .unwrap_or(EOS_TOKEN_IDS[0]);
            self.logits.fill(f32::NEG_INFINITY);
            self.logits[token as usize] = 1.;
            Ok(token)
        }
        fn decode_step(&mut self, token: u32) -> Result<u32, String> {
            self.prefill(&[token])
        }
        fn logits(&self) -> &[f32] {
            &self.logits
        }
    }

    impl Qwen4ServingLane for ScriptLane {
        fn eos_ids(&self) -> &[u32] {
            &EOS_TOKEN_IDS
        }
        fn restore_turn(
            &mut self,
            _: &mut Qwen4PrefixCache,
            prompt: &[u32],
        ) -> Result<Option<CacheReuse>, String> {
            let previous = self.previous.lock().unwrap();
            if previous.is_empty()
                || previous.len() >= prompt.len()
                || !prompt.starts_with(&previous)
            {
                return Ok(None);
            }
            self.pos = previous.len();
            Ok(Some(CacheReuse {
                tokens: self.pos,
                from_ssd: false,
            }))
        }
        fn store_turn(&mut self, _: &mut Qwen4PrefixCache, prompt: &[u32]) -> Result<bool, String> {
            *self.previous.lock().unwrap() = prompt.to_vec();
            Ok(false)
        }
    }

    #[test]
    fn qwen4_batch_multi_lane_matches_solo_and_streams_typed_tools() {
        let dir = Scratch::new();
        tokenizer_fixture(&dir.0);
        let tok = Qwen4Tokenizer::from_dir(&dir.0).unwrap();
        let schema = Schema::compile(&serde_json::json!({
            "type":"object","required":["ok"],"properties":{"ok":{"const":true}},"additionalProperties":false
        })).unwrap();
        let tools = r#"[{"type":"function","function":{"name":"write","parameters":{"properties":{"n":{"type":"integer"},"text":{"type":"string"}}}}}]"#;
        let request = |index: usize| Qwen4ServeRequest {
            id: "test",
            messages_json: r#"[{"role":"user","content":"Check it."}]"#,
            tools_json: (index == 0).then_some(tools),
            tool_choice: None,
            effort: if index < 2 { "high" } else { "off" },
            schema: (index == 1).then_some(&schema),
            max_new_tokens: 512,
            sampling: SamplingParams::default(),
            draft_steps: 0,
            suffix_lookup: true,
            requested_adapter: None,
        };
        let script = |index| {
            let text = match index {
                0 => concat!(
                    "check</think>🔧<tool_call>\n<function=write>\n<parameter=n>\n42\n</parameter>\n",
                    "<parameter=text>\n42\n</parameter>\n</function>\n</tool_call>",
                    "<tool_call>\n<function=write>\n<parameter=n>\n3\n</parameter>\n",
                    "<parameter=text>\nfalse\n</parameter>\n</function>\n</tool_call>",
                ),
                1 => "verify</think>\n\n{\"ok\":true}",
                2 => "a",
                _ => "cancel me",
            };
            let mut tokens = if let Some((reasoning, body)) = text.split_once("</think>") {
                let mut ids = tok.tokenize_segment(reasoning, false).unwrap();
                ids.push(THINK_CLOSE_ID);
                // Exercise XML delimiters streamed one ordinary byte at a time.
                ids.extend(tok.tokenize_segment(body, false).unwrap());
                ids
            } else {
                tok.tokenize_segment(text, false).unwrap()
            };
            tokens.push(EOS_TOKEN_IDS[index % 2]);
            if index == 1 {
                let boundary = tokens.iter().position(|&id| id == THINK_CLOSE_ID).unwrap();
                assert!(boundary > 0);
            }
            tokens
        };
        let prior = std::sync::Arc::new(Mutex::new({
            let plan = prompt_plan(&tok, &request(2)).unwrap();
            plan.tokens[..*plan.boundaries.last().unwrap()].to_vec()
        }));
        let make = |index| -> Result<Box<dyn Qwen4ServingLane>, String> {
            Ok(Box::new(ScriptLane {
                pos: 0,
                input_len: prompt_plan(&tok, &request(index))?.tokens.len(),
                generated: script(index),
                logits: vec![f32::NEG_INFINITY; 248_320],
                previous: if index == 2 {
                    prior.clone()
                } else {
                    Default::default()
                },
            }))
        };
        let backend_cache = Qwen4PrefixCache::new(0, cache_metadata(), None).unwrap();
        let mut backend =
            Qwen4ServingBackend::from_factory(&dir.0, 4, Some(backend_cache), make).unwrap();
        let mut output = std::array::from_fn::<_, 4, _>(|_| Vec::new());
        let barrier = std::sync::Barrier::new(4);
        let barrier = &barrier;
        let mut callbacks: Vec<_> = output
            .iter_mut()
            .enumerate()
            .map(|(index, events)| {
                move |event| {
                    if matches!(&event, Qwen4ServingEvent::Start { .. }) {
                        barrier.wait();
                    }
                    let end = index == 3 && matches!(&event, Qwen4ServingEvent::Content(_));
                    events.push(event);
                    !end
                }
            })
            .collect();
        let jobs = callbacks
            .iter_mut()
            .enumerate()
            .map(|(index, emit)| Qwen4ServeJob {
                request: request(index),
                on_event: emit,
            })
            .collect();
        let stats: Vec<_> = backend
            .serve_batch(jobs)
            .unwrap()
            .into_iter()
            .map(Result::unwrap)
            .collect();
        drop(callbacks);
        assert_eq!(stats[0].finish_reason, "tool_calls");
        assert_eq!(stats[1].finish_reason, "stop");
        assert_eq!(stats[2].finish_reason, "stop");
        assert!(stats[2].cached_tokens > 0);
        assert_eq!(stats[3].finish_reason, "cancelled");
        let output_text = |events: &[Qwen4ServingEvent]| {
            events
                .iter()
                .filter_map(|event| {
                    if let Qwen4ServingEvent::Content(text) = event {
                        Some(text.as_str())
                    } else {
                        None
                    }
                })
                .collect::<String>()
        };
        assert_eq!(output_text(&output[0]), "🔧");
        assert_eq!(output_text(&output[1]), "\n\n{\"ok\":true}");
        let arguments: Vec<Value> = output[0]
            .iter()
            .filter_map(|event| {
                if let Qwen4ServingEvent::ToolCall { arguments, .. } = event {
                    Some(serde_json::from_str(arguments).unwrap())
                } else {
                    None
                }
            })
            .collect();
        assert_eq!(
            arguments,
            [
                serde_json::json!({"n":42,"text":"42"}),
                serde_json::json!({"n":3,"text":"false"}),
            ]
        );
        for (index, batched) in stats.iter().enumerate().take(3) {
            let mut solo = make(index).unwrap();
            let request = request(index);
            let plan = prompt_plan(&tok, &request).unwrap();
            let mut sampler = request.schema.map(|schema| {
                StructuredSampler::for_qwen4(schema, &backend.vocabulary, request.effort, None)
                    .unwrap()
            });
            let mut ids = Vec::new();
            let stats = run_lane(
                solo.as_mut(),
                &plan,
                &request,
                None,
                sampler.as_mut(),
                Instant::now(),
                &mut |event| {
                    if let TokenEvent::Token(id) = event {
                        ids.push(id);
                    }
                    true
                },
            )
            .unwrap();
            assert_eq!(stats.completion_tokens, script(index).len());
            assert_eq!(stats.token_ids, batched.token_ids);
            if index != 1 {
                assert_eq!(ids, script(index)[..script(index).len() - 1]);
            }
        }
    }
    fn script_adapter(name: Option<&str>) -> Result<crate::lora::AdapterFingerprint, String> {
        match name {
            None => Ok(crate::lora::BASE_ADAPTER_FP),
            Some("a") => Ok([0xA1; 16]),
            Some("b") => Ok([0xB2; 16]),
            Some(other) => Err(format!("model_not_found: LoRA adapter {other:?} is not loaded")),
        }
    }

    /// Writes bytes into every state buffer that identify (adapter, token history).
    fn paint(buffers: &[DeviceBuffer], fp: &crate::lora::AdapterFingerprint, tokens: &[u32]) {
        let mut seed = 0xcbf2_9ce4_8422_2325u64;
        for b in fp.iter().copied().chain(tokens.iter().flat_map(|t| t.to_le_bytes())) {
            seed = (seed ^ b as u64).wrapping_mul(0x100_0000_01b3);
        }
        for (i, buf) in buffers.iter().enumerate() {
            let s = seed ^ (i as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15);
            let bytes: Vec<u8> = (0..buf.len_bytes())
                .map(|j| (s.wrapping_add(j as u64).wrapping_mul(0x2545_F491_4F6C_DD1D) >> 56) as u8)
                .collect();
            bare_cuda::copy_to_device_sync(buf.as_device_ptr(), &bytes).unwrap();
        }
    }

    fn snapshot_bytes(s: &Qwen4Snapshot) -> Vec<u8> {
        let mut out: Vec<u8> = s.tokens.iter().flat_map(|t| t.to_le_bytes()).collect();
        out.extend(s.logits.iter().flat_map(|v| v.to_le_bytes()));
        for group in [
            &s.linear_conv_bf16,
            &s.linear_ssm_f32,
            &s.qsa_k_bf16,
            &s.qsa_v_bf16,
            &s.qsa_indexer_block_keys_bf16,
            &s.qsa_indexer_raw_tail_bf16,
            &s.ple_token_hist_u32,
            &s.ple_conv_hist_bf16,
        ] {
            for v in group {
                out.extend_from_slice(v);
            }
        }
        out
    }

    /// A scripted lane with real (tiny) device state that goes through the shared
    /// `Qwen4PrefixCache` L1 and `.bssd` L2. Every restore is checked against the bytes
    /// this lane's adapter would have produced for the restored tokens.
    struct AdapterLane {
        pos: usize,
        input_len: usize,
        generated: Vec<u32>,
        logits: Vec<f32>,
        fp: crate::lora::AdapterFingerprint,
        view: Qwen4DeviceStateView,
        buffers: Vec<DeviceBuffer>,
        ctx: std::sync::Arc<bare_cuda::CudaContext>,
        contamination: std::sync::Arc<Mutex<Vec<String>>>,
    }

    impl AdapterLane {
        fn new(
            ctx: std::sync::Arc<bare_cuda::CudaContext>,
            input_len: usize,
            generated: Vec<u32>,
            contamination: std::sync::Arc<Mutex<Vec<String>>>,
        ) -> Self {
            ctx.set_current().unwrap();
            let cap = 512usize;
            let (conv, ssm_h, ssm_d, kv_heads, head_dim, idx_dim, ratio, vocab) = (4, 1, 2, 1, 4, 4, 4, 8);
            let mut buffers = Vec::new();
            let mut alloc = |bytes: usize| {
                let b = DeviceBuffer::alloc(bytes).unwrap();
                let ptr = b.as_device_ptr();
                buffers.push(b);
                ptr
            };
            let view = Qwen4DeviceStateView {
                pos: 0,
                vocab_size: vocab,
                num_linear: 1,
                num_qsa: 1,
                num_ple: 1,
                kv_heads,
                head_dim,
                indexer_head_dim: idx_dim,
                indexer_compress_ratio: ratio,
                conv_dim: conv,
                ssm_heads: ssm_h,
                ssm_dim: ssm_d,
                linear_conv_bf16: vec![alloc(3 * conv * 2)],
                linear_ssm_f32: vec![alloc(ssm_h * ssm_d * ssm_d * 4)],
                qsa_k_bf16: vec![alloc(cap * kv_heads * head_dim * 2)],
                qsa_v_bf16: vec![alloc(cap * kv_heads * head_dim * 2)],
                qsa_indexer_block_keys_bf16: vec![alloc(cap.div_ceil(ratio) * idx_dim * 2)],
                qsa_indexer_raw_tail_bf16: vec![alloc(ratio * idx_dim * 2)],
                ple_token_hist_u32: vec![alloc(8)],
                ple_conv_hist_bf16: vec![alloc(9 * conv * 2)],
                logits_ptr: alloc(vocab * 4),
                drafter: None,
            };
            Self {
                pos: 0,
                input_len,
                generated,
                logits: vec![f32::NEG_INFINITY; 248_320],
                fp: crate::lora::BASE_ADAPTER_FP,
                view,
                buffers,
                ctx,
                contamination,
            }
        }
    }

    impl BareModelEngine for AdapterLane {
        fn model_type(&self) -> &'static str {
            "qwen4_moe"
        }
        fn eos_token_id(&self) -> u32 {
            EOS_TOKEN_IDS[0]
        }
        fn vocab_size(&self) -> usize {
            248_320
        }
        fn max_seq_len(&self) -> usize {
            512
        }
        fn pos(&self) -> usize {
            self.pos
        }
        fn reset_caches(&mut self) -> Result<(), String> {
            self.pos = 0;
            Ok(())
        }
        fn prefix_reuse_len(&self, _: &[u32]) -> usize {
            0
        }
        fn prefill(&mut self, tokens: &[u32]) -> Result<u32, String> {
            self.pos += tokens.len();
            let token = self
                .generated
                .get(self.pos.saturating_sub(self.input_len))
                .copied()
                .unwrap_or(EOS_TOKEN_IDS[0]);
            self.logits.fill(f32::NEG_INFINITY);
            self.logits[token as usize] = 1.;
            Ok(token)
        }
        fn decode_step(&mut self, token: u32) -> Result<u32, String> {
            self.prefill(&[token])
        }
        fn logits(&self) -> &[f32] {
            &self.logits
        }
    }

    impl Qwen4ServingLane for AdapterLane {
        fn eos_ids(&self) -> &[u32] {
            &EOS_TOKEN_IDS
        }
        fn select_lora(&mut self, name: Option<&str>) -> Result<crate::lora::AdapterFingerprint, String> {
            self.fp = script_adapter(name)?;
            Ok(self.fp)
        }
        fn restore_turn(
            &mut self,
            cache: &mut Qwen4PrefixCache,
            prompt: &[u32],
        ) -> Result<Option<CacheReuse>, String> {
            self.ctx.set_current().map_err(cuda_error)?;
            let use_ = Qwen4CacheUse { min_trailing: 1, has_visual: false };
            let l1 = cache.best(prompt, use_);
            let l2 = cache.ssd_tier().map_or(0, |t| t.best_reuse(prompt, false));
            let from_ssd = l2 > l1.map_or(0, |(_, rows)| rows);
            let restored = if from_ssd {
                cache.restore_from_l2(&mut self.view, prompt, use_)?
            } else if let Some((index, _)) = l1 {
                Some(cache.restore(index, &mut self.view)?)
            } else {
                None
            };
            let Some((tokens, pos)) = restored else { return Ok(None) };
            let got = Qwen4Snapshot::capture_from_device(&self.view, &tokens, cache.metadata(), None)?;
            paint(&self.buffers, &self.fp, &tokens);
            let want = Qwen4Snapshot::capture_from_device(&self.view, &tokens, cache.metadata(), None)?;
            if snapshot_bytes(&got) != snapshot_bytes(&want) {
                let msg = format!("adapter {:02x} restored another adapter's state ({pos} tokens)", self.fp[0]);
                self.contamination.lock().unwrap().push(msg.clone());
                return Err(msg);
            }
            if !from_ssd {
                // Restoring consumes the L1 entry; keep a copy for same-adapter lanes.
                cache.put(want)?;
            }
            self.pos = pos;
            Ok(Some(CacheReuse { tokens: pos, from_ssd }))
        }
        fn store_turn(&mut self, cache: &mut Qwen4PrefixCache, tokens: &[u32]) -> Result<bool, String> {
            self.ctx.set_current().map_err(cuda_error)?;
            paint(&self.buffers, &self.fp, tokens);
            self.view.pos = tokens.len();
            let spilled = cache.spill_to_l2(&self.view, tokens, tokens.len())?;
            let snapshot = Qwen4Snapshot::capture_from_device(&self.view, tokens, cache.metadata(), None)?;
            match cache.put(snapshot) {
                Ok(()) => Ok(spilled),
                Err(_) if spilled => Ok(true),
                Err(error) => Err(error),
            }
        }
    }

    /// Four concurrent lanes on adapters `a`, `b`, base and `a` share one prefix cache and
    /// `.bssd` tier while sending the very same prompt. Turn 1 stores each adapter's state;
    /// turn 2 hits L1 and a cold cache over the same directory hits L2, every lane getting
    /// its own adapter's bytes back.
    #[test]
    fn qwen4_batch_mixed_adapters_share_cache_without_contamination() {
        let Ok(device) = bare_cuda::CudaDevice::get(0) else { return };
        let ctx = std::sync::Arc::new(bare_cuda::CudaContext::primary(&device).unwrap());
        let dir = Scratch::new();
        tokenizer_fixture(&dir.0);
        let tok = Qwen4Tokenizer::from_dir(&dir.0).unwrap();
        let adapters = [Some("a"), Some("b"), None, Some("a")];
        let request = |adapter: Option<&'static str>| Qwen4ServeRequest {
            id: "adapter-test",
            messages_json: r#"[{"role":"user","content":"Same question for everyone."}]"#,
            tools_json: None,
            tool_choice: None,
            effort: "off",
            schema: None,
            max_new_tokens: 8,
            sampling: SamplingParams::default(),
            draft_steps: 0,
            suffix_lookup: false,
            requested_adapter: adapter,
        };
        let plan = prompt_plan(&tok, &request(None)).unwrap();
        let boundary = *plan.boundaries.last().unwrap();
        assert!(boundary > 0 && boundary < plan.tokens.len());
        let mut reply = tok.tokenize_segment("ok", false).unwrap();
        reply.push(EOS_TOKEN_IDS[0]);
        let contamination = std::sync::Arc::new(Mutex::new(Vec::new()));
        let metadata = cache_metadata();
        let l2 = SsdCacheConfig::new(dir.0.join("ssd"), 64 << 20);
        let make_backend = |l1_bytes: usize| {
            let tier = SsdPrefixTier::open(l2.clone(), metadata.fingerprint()).unwrap();
            let cache = Qwen4PrefixCache::new(l1_bytes, metadata.clone(), Some(tier)).unwrap();
            Qwen4ServingBackend::from_factory(&dir.0, 4, Some(cache), |_| {
                Ok(Box::new(AdapterLane::new(ctx.clone(), plan.tokens.len(), reply.clone(), contamination.clone())))
            })
            .unwrap()
        };
        // One concurrent turn; the barrier holds every lane at `Start` (after its restore,
        // before its store) so turn-1 lookups cannot see same-turn stores.
        let turn = |backend: &mut Qwen4ServingBackend| -> Vec<Qwen4ServingStats> {
            let barrier = std::sync::Barrier::new(4);
            let barrier = &barrier;
            let mut callbacks: Vec<_> = (0..4)
                .map(|_| {
                    move |event: Qwen4ServingEvent| {
                        if matches!(event, Qwen4ServingEvent::Start { .. }) {
                            barrier.wait();
                        }
                        true
                    }
                })
                .collect();
            let jobs = callbacks
                .iter_mut()
                .zip(adapters)
                .map(|(emit, adapter)| Qwen4ServeJob { request: request(adapter), on_event: emit })
                .collect();
            backend.serve_batch(jobs).unwrap().into_iter().map(Result::unwrap).collect()
        };

        let mut backend = make_backend(64 << 20);
        let first = turn(&mut backend);
        assert!(first.iter().all(|s| s.cached_tokens == 0 && s.finish_reason == "stop"), "{first:?}");
        {
            let cache = backend.cache.as_ref().unwrap().lock().unwrap();
            assert_eq!(cache.stored_slots(), 4);
            // `a` was spilled twice for the same tokens (deduplicated); `b` and base once.
            assert_eq!(cache.ssd_tier().unwrap().len(), 3);
        }
        let second = turn(&mut backend);
        for (stats, adapter) in second.iter().zip(adapters) {
            assert_eq!((stats.cached_tokens, stats.ssd_restored), (boundary, false), "{adapter:?}: {stats:?}");
        }
        drop(backend);

        // Cold L1 over the same `.bssd` directory: every adapter restores from disk.
        let mut cold = make_backend(0);
        let third = turn(&mut cold);
        for (stats, adapter) in third.iter().zip(adapters) {
            assert_eq!((stats.cached_tokens, stats.ssd_restored), (boundary, true), "{adapter:?}: {stats:?}");
        }
        assert!(contamination.lock().unwrap().is_empty(), "{:?}", contamination.lock().unwrap());

        // An adapter no lane has loaded fails its own request only.
        let mut emit = |_: Qwen4ServingEvent| true;
        let job = Qwen4ServeJob { request: request(Some("ghost")), on_event: &mut emit };
        let err = cold.serve_batch(vec![job]).unwrap().remove(0).unwrap_err();
        assert!(err.starts_with("model_not_found:"), "{err}");
    }
}
