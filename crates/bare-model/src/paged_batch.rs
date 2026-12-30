//! Shared paged global-KV pool and multi-lane batched decode on one `InklingEngine`.
//!
//! Inkling-2-Mini's 48 effective layers include 8 global-attention visits (physical
//! layers 5 / 11 / 17 / 23, twice through the loop core); only they need full-context KV.
//! `PagedKvPool` holds that KV for every lane in 64-token pages (2 MiB per page across the
//! 8 visits: 8 x 2 x 64 x 2 KiB), up to 262,144 tokens (8 GiB), sized against the
//! `MemoryGuard`. Each lane owns small sliding-window rings for the 40 local visits, its
//! four conv states per layer and their verify save slots.
//!
//! `InklingBatchEngine` admits up to `MAX_LANES` sequences (each prefilled with the
//! engine's normal batched prefill, then moved into its rings / pages) and steps all
//! active lanes together: one forward over `sum(rows)` <= 8 rows, where every row-wise op
//! (embedding, norms, dense projections, MoE, LM head) runs once for all lanes, so the
//! weights are read once per step instead of once per sequence, and the per-sequence ops
//! (short convs, q / k clips, KV writes, attention) run per lane on the lane's own state.
//! The block kernels' per-row arithmetic does not depend on the block size or on the
//! other rows, so every lane's tokens are bit-identical to running it alone.

use std::collections::HashMap;
use std::sync::Arc;
use std::time::Instant;

use bare_cuda::kernels::{ConvCommitEntry, KV_PAGE_TOKENS};
use bare_cuda::{CudaGraphExec, CudaStream, DeviceBuffer};
use bare_cuda::vmm::{VmmBackingMode, VmmSlabStats};
use crate::qwen4_batch::BudgetedKvSlabs;
use bare_runtime::arena::{UnifiedArena, DEFAULT_ARENA_ALIGN};
use bare_runtime::mem_guard::MemoryGuard;
use bare_runtime::vmm_budget::VmmBudgetTracker;

use super::{InklingEngine, LaneView, MAX_VERIFY_B};
use crate::sampling::{Rng, SamplingParams, TokenHistory};

/// Tokens per page of the global KV pool.
pub const PAGE_TOKENS: usize = KV_PAGE_TOKENS;
/// Most lanes stepped together (one row each in a verify-sized block).
///
/// Fixed on its own so that widening `MAX_VERIFY_B` leaves lane count and lane
/// memory unchanged; lanes must still fit in one verify block.
pub const MAX_LANES: usize = 8;
const _: () = assert!(MAX_LANES <= MAX_VERIFY_B);
/// Default pool capacity: 262,144 tokens.
pub const DEFAULT_POOL_TOKENS: usize = 1 << 18;

fn alloc_in(arena: &mut UnifiedArena, bytes: usize) -> Result<u64, String> {
    arena.alloc_aligned(bytes.max(16), DEFAULT_ARENA_ALIGN).map(|s| s.device_ptr).map_err(|e| e.to_string())
}

/// Preview the stack suffix before popping it. On failure neither the
/// free list, the lane, nor the physical high water mark has changed.
fn reserve_pages(
    free: &mut Vec<i32>,
    pages: &mut Vec<i32>,
    high_water: &mut usize,
    need: usize,
    commit: impl FnOnce(usize) -> Result<(), String>,
) -> Result<(), String> {
    let count = need.saturating_sub(pages.len());
    if count == 0 {
        return Ok(());
    }
    let start = free.len().checked_sub(count).ok_or("KV pool exhausted")?;
    let end = *free[start..].iter().max().unwrap() as usize + 1;
    if end > *high_water {
        commit(end)?;
        *high_water = end;
    }
    pages.extend(free.drain(start..).rev());
    Ok(())
}

/// Global-attention KV for all lanes in fixed-size pages.
pub struct PagedKvPool {
    slabs: BudgetedKvSlabs,
    /// Shared with the live Inkling prefix so denials stay on one counter.
    budget: Option<Arc<VmmBudgetTracker>>,
    high_water_pages: usize,
    plane_page_bytes: usize,
    /// Per effective layer: pool bases (0 for sliding-window layers).
    k_pool: Vec<u64>,
    v_pool: Vec<u64>,
    n_pages: usize,
    free: Vec<i32>,
    /// [max_lanes][max_pages_per_lane] i32 (logical page -> pool page), device visible.
    page_tables: DeviceBuffer,
    max_pages_per_lane: usize,
    bytes: usize,
}

impl PagedKvPool {
    /// Bytes of one page across every global layer of `engine`.
    pub fn page_bytes(engine: &InklingEngine) -> usize {
        let globals = engine.effective_is_local().iter().filter(|&&l| !l).count();
        globals * 2 * PAGE_TOKENS * engine.kv_row_bytes()
    }

    /// A pool of up to `capacity_tokens` (rounded to pages), halved until the
    /// `MemoryGuard` accepts it in eager mode (at least one page per lane).
    pub fn new(engine: &InklingEngine, guard: &MemoryGuard, capacity_tokens: usize, max_lanes: usize) -> Result<Self, String> {
        let is_local = engine.effective_is_local();
        let globals: Vec<usize> = (0..is_local.len()).filter(|&i| !is_local[i]).collect();
        engine.ctx.set_current().map_err(|e| e.to_string())?;
        let plane_page_bytes = PAGE_TOKENS.checked_mul(engine.kv_row_bytes()).ok_or("page size overflow")?;
        let page_bytes = plane_page_bytes.checked_mul(2 * globals.len()).ok_or("pool size overflow")?;
        let mut n_pages = capacity_tokens.div_ceil(PAGE_TOKENS).max(max_lanes);
        if n_pages == 0 || n_pages > i32::MAX as usize || globals.is_empty() || max_lanes == 0 {
            return Err("invalid Inkling pool geometry".into());
        }
        let budget = &engine.kv.budget;
        let active = engine.kv.slabs.mode() == VmmBackingMode::Vmm;
        if !active {
            let limits = budget.snapshot();
            let resident = limits.fixed_resident_bytes.saturating_add(engine.vmm_stats().committed_bytes as u64);
            loop {
                let bytes = n_pages.checked_mul(page_bytes).ok_or("pool size overflow")? as u64;
                if bytes <= limits.hard_ceiling_bytes.saturating_sub(resident) && guard.check_headroom(bytes).is_ok() {
                    break;
                }
                if n_pages == max_lanes {
                    return Err("insufficient headroom for eager Inkling KV pool".into());
                }
                n_pages = (n_pages / 2).max(max_lanes);
            }
        }
        let bytes = n_pages.checked_mul(page_bytes).ok_or("pool size overflow")?;
        let layer_bytes = n_pages * plane_page_bytes;
        let slabs = BudgetedKvSlabs::new(vec![layer_bytes; 2 * globals.len()], budget.clone())?;
        if (slabs.mode() == VmmBackingMode::Vmm) != active {
            return Err("Inkling KV backing mode changed during pool creation".into());
        }
        let (mut k_pool, mut v_pool) = (vec![0u64; is_local.len()], vec![0u64; is_local.len()]);
        for (index, &i) in globals.iter().enumerate() {
            k_pool[i] = slabs.ptr(2 * index).unwrap();
            v_pool[i] = slabs.ptr(2 * index + 1).unwrap();
        }
        let max_pages_per_lane = n_pages;
        let table_bytes = max_lanes.checked_mul(n_pages * 4).ok_or("page table overflow")?;
        let page_tables = DeviceBuffer::alloc_managed(table_bytes).map_err(|e| e.to_string())?;
        Ok(Self {
            slabs,
            budget: Some(budget.clone()),
            high_water_pages: 0,
            plane_page_bytes,
            k_pool,
            v_pool,
            n_pages,
            free: (0..n_pages as i32).rev().collect(),
            page_tables,
            max_pages_per_lane,
            bytes,
        })
    }

    pub fn capacity_tokens(&self) -> usize {
        self.n_pages * PAGE_TOKENS
    }

    pub fn free_pages(&self) -> usize {
        self.free.len()
    }

    pub fn total_pages(&self) -> usize {
        self.n_pages
    }

    pub fn vmm_stats(&self) -> VmmSlabStats {
        self.slabs.stats()
    }

    /// Denied VMM commits for this pool's shared KV budget.
    pub fn vmm_denied_total(&self) -> u64 {
        crate::kv_slab::vmm_denied_count(self.budget.as_deref())
    }

    /// Logical capacity in bytes, excluding granule padding.
    pub fn bytes(&self) -> usize {
        self.bytes
    }

    fn table_ptr(&self, slot: usize) -> u64 {
        self.page_tables.as_device_ptr() + (slot * self.max_pages_per_lane * 4) as u64
    }

    /// Grows lane `slot`'s page list to cover `tokens` positions.
    fn ensure(&mut self, slot: usize, pages: &mut Vec<i32>, tokens: usize, stream: &CudaStream) -> Result<(), String> {
        let need = tokens.div_ceil(PAGE_TOKENS);
        if need > self.max_pages_per_lane {
            return Err(format!("lane needs {need} pages, table holds {}", self.max_pages_per_lane));
        }
        let old = pages.len();
        if need <= old {
            return Ok(());
        }
        reserve_pages(&mut self.free, pages, &mut self.high_water_pages, need, |end| {
            self.slabs.ensure_all(end * self.plane_page_bytes, stream)?;
            // Publish only after zeroing completes, including pages that can be reused.
            stream.synchronize().map_err(|e| e.to_string())
        })?;
        let start = slot * self.max_pages_per_lane;
        let table = unsafe { self.page_tables.as_host_slice_mut::<i32>() };
        table[start + old..start + need].copy_from_slice(&pages[old..]);
        Ok(())
    }

    fn release(&mut self, pages: &mut Vec<i32>) {
        self.free.extend(pages.drain(..).rev());
    }
}

/// One admitted sequence.
#[derive(Debug, Clone)]
pub struct LaneSeq {
    /// Committed positions (prompt + accepted tokens whose KV is written).
    pub pos: usize,
    /// Prompt length.
    pub prompt_len: usize,
    /// Generated tokens (the first comes from the prefill).
    pub generated: Vec<u32>,
    pub max_new: usize,
    pub done: bool,
    /// Per-lane LoRA slot (`0` = base, `1..=K` = loaded adapter `idx + 1`) & fingerprint.
    pub lora_slot: u32,
    pub lora_fp: crate::lora::AdapterFingerprint,
    pages: Vec<i32>,
    /// Temperature / top-p sampling with the lane's own RNG (None: greedy).
    sampler: Option<(SamplingParams, Rng, TokenHistory)>,
}

/// Per-step timing of `InklingBatchEngine::step`.
#[derive(Debug, Clone, Copy, Default)]
pub struct BatchStepStats {
    pub lanes: usize,
    pub rows: usize,
    pub ms: f64,
}

/// Per-row LoRA slot table (`[max_lanes] u32`, managed): row `r` of a batched step reads
/// slot `table[r]` (`0` = unadapted base, `1..=K` = loaded adapter `idx + 1`). It lives at
/// a fixed address, so step graphs capture its pointer once and every launch reads the
/// slots the host wrote just before it: lanes swapping adapters never recapture.
struct LoraRowTable {
    buf: DeviceBuffer,
    rows: usize,
}

impl LoraRowTable {
    fn new(rows: usize) -> Result<Self, String> {
        let mut buf = DeviceBuffer::alloc_managed(rows.max(1) * 4).map_err(|e| e.to_string())?;
        unsafe { buf.as_host_slice_mut::<u32>()[..rows].fill(0) };
        Ok(Self { buf, rows })
    }

    /// Writes one slot per row in order; rows past the end go back to base (`0`).
    fn write(&mut self, slots: impl IntoIterator<Item = u32>) {
        let host = unsafe { &mut self.buf.as_host_slice_mut::<u32>()[..self.rows] };
        let mut n = 0;
        for (dst, slot) in host.iter_mut().zip(slots) {
            *dst = slot;
            n += 1;
        }
        host[n..].fill(0);
    }

    fn slots(&self) -> &[u32] {
        unsafe { &self.buf.as_host_slice::<u32>()[..self.rows] }
    }

    fn device_ptr(&self) -> u64 {
        self.buf.as_device_ptr()
    }
}

/// Where a batched forward finds its per-row LoRA slot table (`0`: none, every row uses
/// the engine's active adapter).
pub(crate) trait LoraRowsCell {
    fn set_lora_rows_ptr(&self, ptr: u64);
}

impl LoraRowsCell for InklingEngine {
    fn set_lora_rows_ptr(&self, ptr: u64) {
        self.batch_lora_rows_ptr.set(ptr);
    }
}

/// Binds a per-row LoRA table to the engine for its lifetime and unbinds it (back to `0`)
/// on drop, so an early `?` return or a panic during capture / launch never leaves a stale
/// table behind for the next standalone prefill or decode.
struct LoraRowsBinding<'a, E: LoraRowsCell> {
    engine: &'a mut E,
}

impl<'a, E: LoraRowsCell> LoraRowsBinding<'a, E> {
    fn bind(engine: &'a mut E, ptr: u64) -> Self {
        engine.set_lora_rows_ptr(ptr);
        Self { engine }
    }
}

impl<E: LoraRowsCell> std::ops::Deref for LoraRowsBinding<'_, E> {
    type Target = E;
    fn deref(&self) -> &E {
        self.engine
    }
}

impl<E: LoraRowsCell> std::ops::DerefMut for LoraRowsBinding<'_, E> {
    fn deref_mut(&mut self) -> &mut E {
        self.engine
    }
}

impl<E: LoraRowsCell> Drop for LoraRowsBinding<'_, E> {
    fn drop(&mut self) {
        self.engine.set_lora_rows_ptr(0);
    }
}

struct StepGraph {
    graph: CudaGraphExec,
    /// ConvCommitEntry table of this lane set, lane-major (kept alive for the graph).
    _table: DeviceBuffer,
    /// Multi-lane per-layer descriptor tables the graph's kernels read.
    _descs: DeviceBuffer,
}

/// Multi-lane batched greedy decode with a shared paged global-KV pool.
pub struct InklingBatchEngine {
    _arena: UnifiedArena,
    max_lanes: usize,
    lane_ring: usize,
    eos: u32,
    /// Static per-slot state pointers (rows set per step).
    views: Vec<LaneView>,
    lanes: Vec<Option<LaneSeq>>,
    base_pos: DeviceBuffer, // [max_lanes] i32
    commit_slots: DeviceBuffer, // [max_lanes] i32 (zeros: one-row steps commit save slot 0)
    /// Step graphs keyed by lane set only: adapters are data (`row_adapters`), not topology.
    graphs: HashMap<Vec<usize>, StepGraph>,
    pool: PagedKvPool,
    /// Per-row LoRA slots of the current step (bound to the engine around capture / launch).
    row_adapters: LoraRowTable,
    /// `engine.loaded_loras().len()` the cached graphs were captured with.
    captured_lora_count: usize,
    /// Step graphs captured so far.
    step_graph_captures: usize,
    lane_bytes: usize,
}

impl InklingEngine {
    /// Per effective layer: sliding-window (true) or global attention.
    pub(crate) fn effective_is_local(&self) -> Vec<bool> {
        let tc = &self.cfg.text_config;
        let mut v = vec![false; self.kv_caps.len()];
        let (cs, ce) = (tc.loop_config.core_start, tc.loop_config.core_end);
        let mut mark = |l: usize, pass: usize| v[self.effective_layer_id(l, pass)] = tc.is_local_layer(l);
        for l in 0..cs {
            mark(l, 0);
        }
        for pass in 0..tc.loop_config.num_passes {
            for l in cs..ce {
                mark(l, pass);
            }
        }
        for l in ce..tc.num_hidden_layers {
            mark(l, 0);
        }
        v
    }

    /// Enqueues one batched step for `self.lanes` (set by the caller): the forward over
    /// `rows` rows, then every lane's conv states from save slot `slots[lane]`.
    fn enqueue_lanes_step(&self, rows: usize, table: u64, per_lane: i32, n_lanes: u32, slots: u64) -> Result<(), String> {
        self.enqueue_verify_block(rows, 0)?;
        self.kernels.conv_commit_lanes(&self.stream, table, per_lane, n_lanes, slots).map_err(|e| e.to_string())
    }
}

impl InklingBatchEngine {
    /// Device bytes of one lane's private state (rings, conv states, save slots).
    pub fn lane_bytes(engine: &InklingEngine) -> usize {
        let tc = &engine.cfg.text_config;
        let kv_row = engine.kv_row_bytes();
        let ring = tc.sliding_window_size + MAX_VERIFY_B - 1;
        let (conv_kv, conv_h) = (3 * kv_row, 3 * tc.hidden_size * 2);
        engine
            .effective_is_local()
            .iter()
            .map(|&local| {
                (if local { 2 * ring * kv_row } else { 0 })
                    + (1 + MAX_VERIFY_B) * (2 * conv_kv + 2 * conv_h)
                    + 10 * DEFAULT_ARENA_ALIGN
            })
            .sum()
    }

    /// `max_lanes` (1..=8) lane slots and a global-KV pool of up to `pool_tokens`.
    pub fn new(engine: &InklingEngine, guard: &MemoryGuard, max_lanes: usize, pool_tokens: usize) -> Result<Self, String> {
        if !(1..=MAX_LANES).contains(&max_lanes) {
            return Err(format!("max_lanes must be 1..={MAX_LANES}, got {max_lanes}"));
        }
        engine.ctx.set_current().map_err(|e| e.to_string())?;
        let tc = &engine.cfg.text_config;
        let pool = PagedKvPool::new(engine, guard, pool_tokens, max_lanes)?;
        let lane_bytes = Self::lane_bytes(engine);
        let mut arena = UnifiedArena::allocate_device(max_lanes * lane_bytes, guard).map_err(|e| e.to_string())?;
        let is_local = engine.effective_is_local();
        let n = is_local.len();
        let kv_row = engine.kv_row_bytes();
        let lane_ring = tc.sliding_window_size + MAX_VERIFY_B - 1;
        let (conv_kv, conv_h) = (3 * kv_row, 3 * tc.hidden_size * 2);
        let base_pos = DeviceBuffer::alloc_managed(max_lanes * 4).map_err(|e| e.to_string())?;
        let mut views = Vec::with_capacity(max_lanes);
        for slot in 0..max_lanes {
            let (mut k, mut v, mut caps, mut paged) = (vec![0; n], vec![0; n], vec![0; n], vec![false; n]);
            let mut conv: [Vec<u64>; 4] = Default::default();
            let mut saved: [Vec<u64>; 4] = Default::default();
            for i in 0..n {
                if is_local[i] {
                    k[i] = alloc_in(&mut arena, lane_ring * kv_row)?;
                    v[i] = alloc_in(&mut arena, lane_ring * kv_row)?;
                    caps[i] = lane_ring;
                } else {
                    k[i] = pool.k_pool[i];
                    v[i] = pool.v_pool[i];
                    caps[i] = 1;
                    paged[i] = true;
                }
                for (c, bytes) in [conv_kv, conv_kv, conv_h, conv_h].into_iter().enumerate() {
                    conv[c].push(alloc_in(&mut arena, bytes)?);
                    saved[c].push(alloc_in(&mut arena, MAX_VERIFY_B * bytes)?);
                }
            }
            views.push(LaneView {
                row0: 0,
                rows: 0,
                base_pos_ptr: base_pos.as_device_ptr() + (slot * 4) as u64,
                k_caches: k,
                v_caches: v,
                kv_caps: caps,
                paged,
                page_table: pool.table_ptr(slot),
                conv,
                saved,
            });
        }
        let mut commit_slots = DeviceBuffer::alloc_managed(max_lanes * 4).map_err(|e| e.to_string())?;
        unsafe { commit_slots.as_host_slice_mut::<i32>()[..max_lanes].fill(0) };
        Ok(Self {
            pool,
            _arena: arena,
            max_lanes,
            lane_ring,
            eos: engine.cfg.eos_token_id,
            views,
            lanes: (0..max_lanes).map(|_| None).collect(),
            base_pos,
            commit_slots,
            graphs: HashMap::new(),
            row_adapters: LoraRowTable::new(max_lanes)?,
            captured_lora_count: engine.loaded_loras().len(),
            step_graph_captures: 0,
            lane_bytes,
        })
    }

    pub fn pool(&self) -> &PagedKvPool {
        &self.pool
    }

    /// Device bytes of all lane slots' private state.
    pub fn lanes_bytes(&self) -> usize {
        self.max_lanes * self.lane_bytes
    }

    pub fn lane(&self, slot: usize) -> Option<&LaneSeq> {
        self.lanes.get(slot).and_then(|l| l.as_ref())
    }

    pub fn active_lanes(&self) -> usize {
        self.lanes.iter().filter(|l| l.as_ref().is_some_and(|s| !s.done)).count()
    }

    /// Drops every captured step graph (the next step per lane set recaptures).
    pub fn clear_graphs(&mut self) {
        self.graphs.clear();
    }

    /// Step graphs captured so far (adapter swaps within a lane set add none).
    pub fn step_graph_captures(&self) -> usize {
        self.step_graph_captures
    }

    /// Per-row LoRA slots written for the most recent step (rows past its lanes: `0`).
    pub fn row_adapter_slots(&self) -> &[u32] {
        self.row_adapters.slots()
    }

    /// Prefills `prompt` on `engine` (its own conversation state is clobbered) and moves
    /// the result into a free lane: sliding-window KV into the lane's rings, global KV
    /// into pool pages, conv states into the lane. Returns the lane slot; its first
    /// generated token is the prefill's argmax.
    pub fn admit(&mut self, engine: &mut InklingEngine, prompt: &[u32], max_new: usize) -> Result<usize, String> {
        self.admit_sampled(engine, prompt, max_new, SamplingParams::default())
    }

    /// `admit` with temperature / top-p sampling (greedy when `sampling.is_greedy()`); the
    /// lane draws from its own `Rng::from_seed(sampling.seed)`.
    pub fn admit_sampled(
        &mut self,
        engine: &mut InklingEngine,
        prompt: &[u32],
        max_new: usize,
        sampling: SamplingParams,
    ) -> Result<usize, String> {
        self.admit_sampled_with_lora(engine, prompt, max_new, sampling, None)
    }

    /// Greedy `admit` bound to a loaded LoRA adapter (`None` = unadapted base).
    pub fn admit_with_lora(
        &mut self,
        engine: &mut InklingEngine,
        prompt: &[u32],
        max_new: usize,
        lora_name: Option<&str>,
    ) -> Result<usize, String> {
        self.admit_sampled_with_lora(engine, prompt, max_new, SamplingParams::default(), lora_name)
    }

    /// `admit_sampled` bound to a specific loaded LoRA adapter (`None` = unadapted base).
    /// The prompt is prefilled with that adapter active; the lane then keeps its slot for
    /// every batched step, whatever adapters the other lanes use.
    pub fn admit_sampled_with_lora(
        &mut self,
        engine: &mut InklingEngine,
        prompt: &[u32],
        max_new: usize,
        sampling: SamplingParams,
        lora_name: Option<&str>,
    ) -> Result<usize, String> {
        let (lora_slot, lora_fp) = engine.lora_adapter_slot(lora_name)?;
        let slot = self.lanes.iter().position(|l| l.is_none()).ok_or("no free lane")?;
        if prompt.is_empty() || max_new == 0 {
            return Err(String::from("admit: empty prompt or max_new == 0"));
        }
        // The prefill is a single-sequence forward: no per-row table, the selected adapter
        // applies to every row.
        let mut bound = LoraRowsBinding::bind(engine, 0);
        let engine = &mut *bound;
        let selected = engine.select_lora(lora_name)?;
        debug_assert_eq!(selected, lora_fp);
        engine.ctx.set_current().map_err(|e| e.to_string())?;
        engine.reset_caches()?;
        let greedy_first = engine.prefill_chunked(prompt, &[], |_, _, _, _| Ok(()))?;
        let unpadded = engine.cfg.text_config.unpadded_vocab_size;
        let mut sampler = (!sampling.is_greedy()).then(|| {
            let rng = Rng::from_seed(sampling.seed);
            let history = sampling.history(prompt);
            (sampling, rng, history)
        });
        let first = match sampler.as_mut() {
            None => greedy_first,
            Some((sp, rng, history)) => {
                let tok = sp.sample(engine.prefill_logits(), unpadded, history, rng);
                history.push(tok);
                tok
            }
        };
        let pos = engine.pos();
        let mut pages = Vec::new();
        self.pool.ensure(slot, &mut pages, pos + MAX_VERIFY_B, &engine.stream)?;
        let tc = &engine.cfg.text_config;
        let kv_dim = (tc.num_key_value_heads * tc.head_dim) as i32;
        let window = tc.sliding_window_size;
        let view = &self.views[slot];
        let k = &engine.kernels;
        let st = &engine.stream;
        let e = |r: Result<(), bare_cuda::CudaError>| r.map_err(|e| e.to_string());
        for i in 0..engine.kv_caps.len() {
            let (src_k, src_v, src_cap) = (engine.k_caches[i], engine.v_caches[i], engine.kv_caps[i] as i32);
            if view.paged[i] {
                e(k.kv_rows_copy(st, src_k, src_v, src_cap, 0, view.k_caches[i], view.v_caches[i], 1, view.page_table, 0, pos as u32, kv_dim))?;
            } else {
                let p0 = pos.saturating_sub(window);
                e(k.kv_rows_copy(st, src_k, src_v, src_cap, 0, view.k_caches[i], view.v_caches[i], self.lane_ring as i32, 0, p0 as i32, (pos - p0) as u32, kv_dim))?;
            }
            let conv_src = [engine.k_conv_caches[i], engine.v_conv_caches[i], engine.attn_conv_caches[i], engine.mlp_conv_caches[i]];
            let conv_kv = 3 * engine.kv_row_bytes();
            let conv_h = 3 * tc.hidden_size * 2;
            for (c, &src) in conv_src.iter().enumerate() {
                let bytes = if c < 2 { conv_kv } else { conv_h };
                e(bare_cuda::copy_device_async(view.conv[c][i], src, bytes, st))?;
            }
        }
        st.synchronize().map_err(|e| e.to_string())?;
        engine.reset_caches()?;
        let done = first == self.eos || max_new <= 1;
        self.lanes[slot] = Some(LaneSeq { pos, prompt_len: prompt.len(), generated: vec![first], max_new, done, lora_slot, lora_fp, pages, sampler });
        Ok(slot)
    }

    /// Frees a lane (and its pages); returns its sequence.
    pub fn release(&mut self, slot: usize) -> Option<LaneSeq> {
        let mut seq = self.lanes.get_mut(slot)?.take()?;
        self.pool.release(&mut seq.pages);
        Some(seq)
    }

    /// One greedy token for every active lane, in a single batched forward (a CUDA graph
    /// per lane set). Lanes reaching EOS or their budget are marked done.
    pub fn step(&mut self, engine: &mut InklingEngine) -> Result<BatchStepStats, String> {
        let t0 = Instant::now();
        let active: Vec<usize> = (0..self.max_lanes)
            .filter(|&s| self.lanes[s].as_ref().is_some_and(|l| !l.done))
            .collect();
        if active.is_empty() {
            return Ok(BatchStepStats::default());
        }
        engine.ctx.set_current().map_err(|e| e.to_string())?;
        let loaded = engine.loaded_loras().len();
        if loaded != self.captured_lora_count {
            // Graphs captured before adapters were (un)loaded have no LoRA nodes.
            self.clear_graphs();
            self.captured_lora_count = loaded;
        }
        let lanes = &self.lanes;
        self.row_adapters.write(active.iter().map(|&slot| lanes[slot].as_ref().unwrap().lora_slot));
        for (row, &slot) in active.iter().enumerate() {
            let lane = self.lanes[slot].as_mut().unwrap();
            self.pool.ensure(slot, &mut lane.pages, lane.pos + MAX_VERIFY_B, &engine.stream)?;
            unsafe {
                engine.batch_tok_ids.as_host_slice_mut::<i32>()[row] = *lane.generated.last().unwrap() as i32;
                self.base_pos.as_host_slice_mut::<i32>()[slot] = lane.pos as i32;
            }
        }
        {
            let mut bound = LoraRowsBinding::bind(engine, self.row_adapters.device_ptr());
            if !self.graphs.contains_key(&active) {
                let g = self.capture(&mut bound, &active)?;
                self.graphs.insert(active.clone(), g);
                self.step_graph_captures += 1;
            }
            self.graphs[&active].graph.launch(&bound.stream).map_err(|e| e.to_string())?;
            bound.stream.synchronize().map_err(|e| e.to_string())?;
        }
        let argmax: Vec<u32> =
            unsafe { engine.batch_argmax_ids.as_host_slice::<i32>()[..active.len()].iter().map(|&v| v as u32).collect() };
        let unpadded = engine.cfg.text_config.unpadded_vocab_size;
        for (row, &slot) in active.iter().enumerate() {
            let eos = self.eos;
            let lane = self.lanes[slot].as_mut().unwrap();
            let tok = match lane.sampler.as_mut() {
                None => argmax[row],
                Some((sp, rng, history)) => {
                    let tok = sp.sample(engine.logits_row_slice(row), unpadded, history, rng);
                    history.push(tok);
                    tok
                }
            };
            lane.pos += 1;
            lane.generated.push(tok);
            if tok == eos || lane.generated.len() >= lane.max_new {
                lane.done = true;
            }
        }
        Ok(BatchStepStats { lanes: active.len(), rows: active.len(), ms: t0.elapsed().as_secs_f64() * 1e3 })
    }

    /// Steps until every lane is done; returns (steps, generated tokens, seconds).
    pub fn run(&mut self, engine: &mut InklingEngine) -> Result<(usize, usize, f64), String> {
        let t0 = Instant::now();
        let (mut steps, mut toks) = (0, 0);
        while self.active_lanes() > 0 {
            toks += self.step(engine)?.rows;
            steps += 1;
        }
        Ok((steps, toks, t0.elapsed().as_secs_f64()))
    }

    fn capture(&self, engine: &mut InklingEngine, active: &[usize]) -> Result<StepGraph, String> {
        let per_lane = 4 * engine.kv_caps.len();
        let mut table =
            DeviceBuffer::alloc_managed(active.len() * per_lane * std::mem::size_of::<ConvCommitEntry>()).map_err(|e| e.to_string())?;
        let tc = &engine.cfg.text_config;
        let (kv_vecs, h_vecs) = ((3 * engine.kv_row_bytes() / 16) as i32, (3 * tc.hidden_size * 2 / 16) as i32);
        let mut lanes = Vec::with_capacity(active.len());
        unsafe {
            let t = std::slice::from_raw_parts_mut(
                table.as_host_slice_mut::<u8>().as_mut_ptr() as *mut ConvCommitEntry,
                active.len() * per_lane,
            );
            for (row, &slot) in active.iter().enumerate() {
                let mut v = self.views[slot].clone();
                v.row0 = row;
                v.rows = 1;
                for i in 0..engine.kv_caps.len() {
                    for c in 0..4 {
                        t[row * per_lane + 4 * i + c] = ConvCommitEntry {
                            saved: v.saved[c][i],
                            cache: v.conv[c][i],
                            vecs: if c < 2 { kv_vecs } else { h_vecs },
                            pad: 0,
                        };
                    }
                }
                lanes.push(v);
            }
        }
        engine.lanes = Some(lanes);
        let desc_bytes = 64 * 1024 * active.len() + 64 * 1024;
        let mut descs = DeviceBuffer::alloc_managed(desc_bytes).map_err(|e| e.to_string())?;
        let host = unsafe { descs.as_host_slice_mut::<u8>().as_mut_ptr() as u64 };
        engine.lane_desc.set((host, descs.as_device_ptr(), desc_bytes, 0));
        let rows = active.len();
        let (tab, slots) = (table.as_device_ptr(), self.commit_slots.as_device_ptr());
        let mut capture_err: Option<String> = None;
        let res = CudaGraphExec::capture(&engine.stream, || {
            if let Err(e) = engine.enqueue_lanes_step(rows, tab, per_lane as i32, rows as u32, slots) {
                capture_err = Some(e);
                return Err(bare_cuda::CudaError {
                    code: -1,
                    name: String::from("CAPTURE_ABORT"),
                    message: String::from("enqueue_lanes_step failed"),
                    op: "enqueue_lanes_step",
                });
            }
            Ok(())
        });
        engine.lanes = None;
        engine.lane_desc.set((0, 0, 0, 0));
        let graph = res.map_err(|e| capture_err.unwrap_or_else(|| e.to_string()))?;
        Ok(StepGraph { graph, _table: table, _descs: descs })
    }
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;
    use std::sync::Arc;
    use std::time::Instant;

    use bare_cuda::{CudaContext, CudaDevice};
    use bare_runtime::comm::NoopCommunicator;
    use bare_runtime::mem_guard::{MemoryGuard, MemoryGuardConfig};

    use super::{InklingBatchEngine, DEFAULT_POOL_TOKENS, MAX_LANES};
    use crate::engine::InklingEngine;
    use crate::{BareTokenizer, InklingModelConfig, InklingTextWeights, QuantConfig, SafetensorsArchive, ShardConfig};

    #[test]
    fn physical_high_water_survives_reuse() {
        let (mut free, mut pages, mut high) = (vec![2, 1, 4], vec![0], 1);
        super::reserve_pages(&mut free, &mut pages, &mut high, 3, |end| {
            assert_eq!(end, 5);
            Ok(())
        }).unwrap();
        assert_eq!(pages, [0, 4, 1]);
        assert_eq!(high, 5);
        free.extend(pages.drain(1..).rev());
        super::reserve_pages(&mut free, &mut pages, &mut high, 4, |_| panic!()).unwrap();
        assert_eq!(pages, [0, 4, 1, 2]);
        assert_eq!(high, 5);
    }

    #[test]
    fn denied_growth_preserves_page_ownership() {
        let (mut free, mut pages, mut high) = (vec![3, 2, 1], vec![0], 1);
        assert!(super::reserve_pages(&mut free, &mut pages, &mut high, 3, |_| Err("OOM".into())).is_err());
        assert!(super::reserve_pages(&mut free, &mut pages, &mut high, 5, |_| panic!()).is_err());
        assert_eq!(free, [3, 2, 1]);
        assert_eq!(pages, [0]);
        assert_eq!(high, 1);
        super::reserve_pages(&mut free, &mut pages, &mut high, 3, |_| Ok(())).unwrap();
        assert_eq!(pages, [0, 1, 2]);
        assert_eq!(free, [3]);
        assert_eq!(high, 3);
    }

    fn model_dir() -> Option<PathBuf> {
        if let Ok(d) = std::env::var("BARE_MODEL_DIR") {
            return Some(PathBuf::from(d));
        }
        let home = std::env::var("HOME").ok()?;
        let snaps = PathBuf::from(home).join(".cache/huggingface/hub/models--thinkingmachines--Inkling-2-Mini/snapshots");
        std::fs::read_dir(snaps).ok()?.flatten().map(|e| e.path()).find(|p| {
            p.join("config.json").exists() && p.join("model-00001-of-00001.safetensors").exists()
        })
    }

    fn env_usize(k: &str, d: usize) -> usize {
        std::env::var(k).ok().and_then(|v| v.parse().ok()).unwrap_or(d)
    }

    /// Standalone greedy reference: prefill, then one-row verify steps (the decode path
    /// the batch rows use), until `max_new` tokens or EOS. Returns (tokens, decode seconds).
    fn standalone(eng: &mut InklingEngine, prompt: &[u32], max_new: usize) -> (Vec<u32>, f64) {
        let eos = eng.config().eos_token_id;
        eng.reset_caches().unwrap();
        let mut out = vec![eng.prefill_chunked(prompt, &[], |_, _, _, _| Ok(())).unwrap()];
        let t0 = Instant::now();
        while out.len() < max_new && *out.last().unwrap() != eos {
            let (am, _) = eng.verify_block_argmax(&[*out.last().unwrap()]).unwrap();
            eng.commit_verified(1).unwrap();
            out.push(am[0]);
        }
        (out, t0.elapsed().as_secs_f64())
    }

    /// Multi-lane batched greedy decode on Inkling-2-Mini: every lane's tokens equal its
    /// standalone run at 1 / 2 / 4 / 8 concurrent lanes, a long-context lane runs from the
    /// paged pool next to short ones, and aggregate tok/s is reported.
    /// Env: BARE_BATCH_PROMPTS (comma-separated prompt files), BARE_BATCH_TOKENS (128),
    /// BARE_BATCH_LONG (40000 tokens; 0 skips), BARE_BATCH_POOL (262144), BARE_BATCH_FP8 (1).
    #[test]
    #[ignore = "needs GPU + Inkling-2-Mini weights"]
    fn batched_lanes_match_standalone() {
        let Some(dir) = model_dir() else {
            eprintln!("skipping: no model directory");
            return;
        };
        let cfg = InklingModelConfig::from_file(dir.join("config.json")).unwrap();
        let quant = QuantConfig::from_file(dir.join("hf_quant_config.json")).unwrap();
        let st = SafetensorsArchive::open(dir.join("model-00001-of-00001.safetensors")).unwrap();
        let tw = InklingTextWeights::bind(&st, &cfg, &quant, ShardConfig::default()).unwrap();
        let tok = BareTokenizer::from_dir(&dir).unwrap();
        let guard = MemoryGuard::new(MemoryGuardConfig::default());
        let dev = CudaDevice::get(0).unwrap();
        let ctx = CudaContext::primary(&dev).unwrap();
        let long = env_usize("BARE_BATCH_LONG", 40_000);
        let max_seq = (long + 1024).max(8192);
        let mut eng = InklingEngine::new(ctx, &st, &tw, cfg.clone(), &guard, Arc::new(NoopCommunicator), max_seq).unwrap();
        if env_usize("BARE_BATCH_FP8", 1) == 1 {
            eng.enable_fp8_dense(&guard).unwrap();
        }
        let gen = env_usize("BARE_BATCH_TOKENS", 128);

        // Eight distinct prompts: given files, cut at different lengths, or built-in texts.
        let texts: Vec<String> = match std::env::var("BARE_BATCH_PROMPTS") {
            Ok(list) => list.split(',').map(|p| std::fs::read_to_string(p).unwrap()).collect(),
            Err(_) => vec![String::from(
                "Explain, step by step, how a paged key-value cache lets many conversations share one GPU. ",
            )],
        };
        let mut prompts: Vec<Vec<u32>> = Vec::new();
        let same = env_usize("BARE_BATCH_SAME", 0) == 1;
        for i in 0..MAX_LANES {
            let i = if same { 0 } else { i };
            let base = tok.encode(&texts[i % texts.len()], false).unwrap();
            let cut = base.len() * (4 + i) / (4 + MAX_LANES);
            let mut p = base[..cut.max(16).min(base.len())].to_vec();
            if base.len() < 16 {
                p = tok.encode(&format!("Lane {i}: {}", texts[i % texts.len()]), false).unwrap();
            }
            prompts.push(p);
        }

        let t_ref = Instant::now();
        let mut refs = Vec::new();
        let mut ref_secs = 0.0;
        for p in &prompts {
            let (r, secs) = standalone(&mut eng, p, gen);
            ref_secs += secs;
            refs.push(r);
        }
        let ref_toks: usize = refs.iter().map(|r| r.len() - 1).sum();
        println!(
            "standalone (M=1 decode, {} prompts of {}..{} tokens): {:.1} tok/s single-stream ({:.1} s total)",
            prompts.len(),
            prompts.iter().map(|p| p.len()).min().unwrap(),
            prompts.iter().map(|p| p.len()).max().unwrap(),
            ref_toks as f64 / ref_secs,
            t_ref.elapsed().as_secs_f64()
        );

        let pool_tokens = env_usize("BARE_BATCH_POOL", DEFAULT_POOL_TOKENS);
        let mut be = InklingBatchEngine::new(&eng, &guard, MAX_LANES, pool_tokens).unwrap();
        println!(
            "memory: global KV pool {} tokens = {:.2} GiB ({} pages x {:.2} MiB), lane state {:.0} MiB for {} lanes, engine arena {:.2} GiB",
            be.pool().capacity_tokens(),
            be.pool().bytes() as f64 / (1u64 << 30) as f64,
            be.pool().total_pages(),
            super::PagedKvPool::page_bytes(&eng) as f64 / (1 << 20) as f64,
            be.lanes_bytes() as f64 / (1 << 20) as f64,
            MAX_LANES,
            eng.arena_bytes() as f64 / (1u64 << 30) as f64
        );
        for b in [1usize, 2, 4, 8] {
            let slots: Vec<usize> = (0..b).map(|i| be.admit(&mut eng, &prompts[i], gen).unwrap()).collect();
            // Warm the graph for this lane set outside the timed loop.
            let t0 = Instant::now();
            let (steps, toks, _) = be.run(&mut eng).unwrap();
            let secs = t0.elapsed().as_secs_f64();
            let mut mismatches = 0;
            for (i, &s) in slots.iter().enumerate() {
                let lane = be.release(s).unwrap();
                if lane.generated != refs[i] {
                    let same = lane.generated.iter().zip(&refs[i]).take_while(|(a, b)| a == b).count();
                    println!("  lane {i}: MISMATCH after {same} tokens ({} vs {})", lane.generated.len(), refs[i].len());
                    mismatches += 1;
                }
            }
            println!(
                "B={b}: {steps} steps, {toks} tokens, {:.1} tok/s aggregate ({:.1} ms/step incl. first-step graph capture), lanes identical to standalone: {}",
                toks as f64 / secs,
                secs * 1e3 / steps.max(1) as f64,
                b - mismatches
            );
            assert_eq!(mismatches, 0, "B={b}: lanes differ from standalone");
        }
        // Steady state (graphs captured): B = 1 / 2 / 4 / 8 again, timing only.
        for b in [1usize, 2, 4, 8] {
            let slots: Vec<usize> = (0..b).map(|i| be.admit(&mut eng, &prompts[i], gen).unwrap()).collect();
            let (steps, toks, secs) = be.run(&mut eng).unwrap();
            for (i, &s) in slots.iter().enumerate() {
                assert_eq!(be.release(s).unwrap().generated, refs[i]);
            }
            println!("steady B={b}: {:.1} tok/s aggregate, {:.2} ms/step", toks as f64 / secs, secs * 1e3 / steps.max(1) as f64);
        }

        // Sampled lanes (temperature 0.8, top-p 0.95, per-lane seeds) vs standalone sampling
        // from the same logits with the same RNG.
        {
            let eos = eng.config().eos_token_id;
            let unpadded = eng.config().text_config.unpadded_vocab_size;
            let sp = |i: usize| crate::sampling::SamplingParams { temperature: 0.8, top_p: 0.95, seed: Some(1000 + i as u64), ..Default::default() };
            let mut srefs = Vec::new();
            for (i, prompt) in prompts.iter().enumerate().take(4) {
                let mut rng = crate::sampling::Rng::from_seed(sp(i).seed);
                eng.reset_caches().unwrap();
                eng.prefill_chunked(prompt, &[], |_, _, _, _| Ok(())).unwrap();
                let mut out = vec![crate::sampling::sample_from_probs(
                    &crate::sampling::logits_to_probs(eng.prefill_logits(), unpadded, 0.8, 0.95),
                    &mut rng,
                )];
                while out.len() < gen && *out.last().unwrap() != eos {
                    eng.verify_block_argmax(&[*out.last().unwrap()]).unwrap();
                    eng.commit_verified(1).unwrap();
                    out.push(crate::sampling::sample_from_probs(
                        &crate::sampling::logits_to_probs(eng.logits_row_slice(0), unpadded, 0.8, 0.95),
                        &mut rng,
                    ));
                }
                srefs.push(out);
            }
            let slots: Vec<usize> = (0..4).map(|i| be.admit_sampled(&mut eng, &prompts[i], gen, sp(i)).unwrap()).collect();
            let (_, toks, secs) = be.run(&mut eng).unwrap();
            let ok = slots.iter().enumerate().filter(|&(i, &s)| be.release(s).unwrap().generated == srefs[i]).count();
            println!("sampled B=4 (T=0.8, top-p 0.95): {:.1} tok/s aggregate, lanes identical to standalone sampling: {ok}/4", toks as f64 / secs);
            assert_eq!(ok, 4);
        }

        if long > 0 {
            let mut text = String::new();
            let mut i = 0;
            while tok.encode(&text, false).unwrap().len() < long {
                text.push_str(&texts[i % texts.len()]);
                text.push_str(&format!("\n\n[section {i}]\n"));
                i += 1;
            }
            let lp: Vec<u32> = tok.encode(&text, false).unwrap()[..long].to_vec();
            let n_long = 32;
            let (lref, _) = standalone(&mut eng, &lp, n_long);
            let t0 = Instant::now();
            let ls = be.admit(&mut eng, &lp, n_long).unwrap();
            let admit_s = t0.elapsed().as_secs_f64();
            let others: Vec<usize> = (0..3).map(|i| be.admit(&mut eng, &prompts[i], n_long).unwrap()).collect();
            let used = be.pool().total_pages() - be.pool().free_pages();
            let (steps, toks, secs) = be.run(&mut eng).unwrap();
            let lane = be.release(ls).unwrap();
            for (i, &s) in others.iter().enumerate() {
                assert_eq!(be.release(s).unwrap().generated[..], refs[i][..n_long.min(refs[i].len())]);
            }
            println!(
                "long context: {long}-token lane + 3 short lanes, {used} pages ({:.2} GiB of pool) in use, admit {:.1} s, {steps} steps {:.1} tok/s aggregate; long lane identical to standalone: {}",
                used as f64 * super::PagedKvPool::page_bytes(&eng) as f64 / (1u64 << 30) as f64,
                admit_s,
                toks as f64 / secs,
                lane.generated == lref
            );
            assert_eq!(lane.generated, lref, "long-context lane differs from standalone");
        }
    }
    struct FakeEngine(std::cell::Cell<u64>);

    impl super::LoraRowsCell for FakeEngine {
        fn set_lora_rows_ptr(&self, ptr: u64) {
            self.0.set(ptr);
        }
    }

    /// The per-row table pointer is bound only while the guard lives and is reset to 0
    /// on success, on an early `?` return and on unwinding.
    #[test]
    fn lora_rows_binding_always_resets_to_zero() {
        use super::LoraRowsBinding;
        let mut e = FakeEngine(std::cell::Cell::new(0));
        let ok = |e: &mut FakeEngine| -> Result<u64, String> {
            let bound = LoraRowsBinding::bind(e, 0xdead_0000);
            Ok(bound.0.get())
        };
        assert_eq!(ok(&mut e), Ok(0xdead_0000));
        assert_eq!(e.0.get(), 0);
        let fail = |e: &mut FakeEngine| -> Result<(), String> {
            let mut bound = LoraRowsBinding::bind(e, 0xbeef_0000);
            assert_eq!(bound.0.get(), 0xbeef_0000);
            let _: &mut FakeEngine = &mut bound;
            Err::<(), String>(String::from("capture failed"))?;
            unreachable!()
        };
        assert_eq!(fail(&mut e), Err(String::from("capture failed")));
        assert_eq!(e.0.get(), 0);
        let panicked = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _bound = LoraRowsBinding::bind(&mut e, 0xcafe_0000);
            panic!("launch failed");
        }));
        assert!(panicked.is_err());
        assert_eq!(e.0.get(), 0);
    }

    /// The row table is zeroed at creation, written in row order, and rows past the
    /// active lanes fall back to base; its device address never changes.
    #[test]
    fn lora_row_table_writes_rows_in_order_at_a_fixed_address() {
        let Ok(dev) = CudaDevice::get(0) else { return };
        let ctx = CudaContext::primary(&dev).unwrap();
        ctx.set_current().unwrap();
        let mut table = super::LoraRowTable::new(MAX_LANES).unwrap();
        assert_eq!(table.slots(), &[0; MAX_LANES]);
        let ptr = table.device_ptr();
        table.write([1, 2, 0, 1]);
        assert_eq!(&table.slots()[..5], &[1, 2, 0, 1, 0]);
        table.write([2, 0]);
        assert_eq!(table.slots(), &[2, 0, 0, 0, 0, 0, 0, 0][..MAX_LANES]);
        assert_eq!(table.device_ptr(), ptr);
    }

    /// Real Inkling-2-Mini with two synthetic dynamic adapters: admitting lanes per
    /// adapter fills `row_adapters` with each lane's slot, `batch_lora_rows_ptr` is 0
    /// outside every step / admit, loading adapters invalidates the cached step graphs
    /// once, and the same lane set `[0, 1]` swapping slots (1, 2) -> (2, 0) recaptures
    /// nothing.
    #[test]
    #[ignore = "needs GPU + Inkling-2-Mini weights"]
    fn mixed_lora_lanes_share_step_graphs_without_recapture() {
        use crate::lora::test_util::{values, write_adapter};
        use crate::lora::{LoraAdapterSpec, BASE_ADAPTER_FP};
        let Some(dir) = model_dir() else {
            eprintln!("skipping: no model directory");
            return;
        };
        let cfg = InklingModelConfig::from_file(dir.join("config.json")).unwrap();
        let quant = QuantConfig::from_file(dir.join("hf_quant_config.json")).unwrap();
        let st = SafetensorsArchive::open(dir.join("model-00001-of-00001.safetensors")).unwrap();
        let tw = InklingTextWeights::bind(&st, &cfg, &quant, ShardConfig::default()).unwrap();
        let guard = MemoryGuard::new(MemoryGuardConfig::default());
        let ctx = CudaContext::primary(&CudaDevice::get(0).unwrap()).unwrap();
        let mut eng = InklingEngine::new(ctx, &st, &tw, cfg.clone(), &guard, Arc::new(NoopCommunicator), 2048).unwrap();
        let mut be = InklingBatchEngine::new(&eng, &guard, 2, 4096).unwrap();
        let prompt = |i: u32| -> Vec<u32> { (0..96u32).map(|j| (j * 7919 + 13 + i * 101) % 50000 + 100).collect() };
        let ptr = |e: &InklingEngine| e.batch_lora_rows_device_ptr();

        // Base-only engine: one capture for lane set [0, 1].
        for i in 0..2 {
            assert_eq!(be.admit(&mut eng, &prompt(i), 8).unwrap(), i as usize);
        }
        be.step(&mut eng).unwrap();
        assert_eq!((be.step_graph_captures(), &be.row_adapter_slots()[..2], ptr(&eng)), (1, &[0, 0][..], 0));
        be.release(0);
        be.release(1);

        // Two adapters touching attention of the first two layers.
        let tc = &cfg.text_config;
        let (h, q_dim) = (tc.hidden_size, tc.num_attention_heads * tc.head_dim);
        let root = std::env::temp_dir().join(format!("bare-paged-lora-{}", std::process::id()));
        let mut seed = 11u64;
        for name in ["a", "b"] {
            let mut t = Vec::new();
            for l in 0..2 {
                let pre = format!("base_model.model.model.llm.layers.{l}.attn.wq_du");
                seed += 1;
                t.push((format!("{pre}.lora_A.weight"), vec![8, h], values(seed, 8 * h, 0.02)));
                seed += 1;
                t.push((format!("{pre}.lora_B.weight"), vec![q_dim, 8], values(seed, q_dim * 8, 0.02)));
            }
            write_adapter(&root.join(name), r#"{"peft_type":"LORA","r":8,"lora_alpha":16}"#, &t);
        }
        let spec = |name: &str| LoraAdapterSpec { name: name.into(), dir: root.join(name), scale: 1.0 };
        let infos = eng.load_lora_adapters(&[spec("a"), spec("b")], false).unwrap();
        let _ = std::fs::remove_dir_all(&root);
        assert_eq!(eng.loaded_loras().len(), 2);

        // Lanes on (a, b): slots (1, 2); the adapter load invalidates the old graph once.
        let s0 = be.admit_sampled_with_lora(&mut eng, &prompt(0), 8, Default::default(), Some("a")).unwrap();
        assert_eq!(ptr(&eng), 0);
        let s1 = be.admit_with_lora(&mut eng, &prompt(1), 8, Some("b")).unwrap();
        assert_eq!((s0, s1), (0, 1));
        assert_eq!((be.lane(0).unwrap().lora_slot, be.lane(0).unwrap().lora_fp), (1, infos[0].fingerprint));
        assert_eq!((be.lane(1).unwrap().lora_slot, be.lane(1).unwrap().lora_fp), (2, infos[1].fingerprint));
        be.step(&mut eng).unwrap();
        assert_eq!((be.step_graph_captures(), &be.row_adapter_slots()[..2], ptr(&eng)), (2, &[1, 2][..], 0));
        be.step(&mut eng).unwrap();
        assert_eq!(be.step_graph_captures(), 2);
        be.release(0);
        be.release(1);

        // Same lane set, slots (2, 0): zero recaptures.
        assert_eq!(be.admit_with_lora(&mut eng, &prompt(2), 8, Some("b")).unwrap(), 0);
        assert_eq!(be.admit_with_lora(&mut eng, &prompt(3), 8, None).unwrap(), 1);
        assert_eq!((be.lane(1).unwrap().lora_slot, be.lane(1).unwrap().lora_fp), (0, BASE_ADAPTER_FP));
        let before = eng.cuda_graph_captures();
        be.step(&mut eng).unwrap();
        assert_eq!((be.step_graph_captures(), &be.row_adapter_slots()[..2], ptr(&eng)), (2, &[2, 0][..], 0));
        assert_eq!(eng.cuda_graph_captures(), before);
        be.run(&mut eng).unwrap();
        assert_eq!(be.step_graph_captures(), 2);
        be.release(0);

        // An unknown adapter or a bad request is refused without taking a lane or
        // leaving a table bound.
        let err = be.admit_with_lora(&mut eng, &prompt(4), 8, Some("ghost")).unwrap_err();
        assert!(err.starts_with("model_not_found:"), "{err}");
        assert!(be.admit_with_lora(&mut eng, &[], 8, Some("a")).is_err());
        assert_eq!((be.lane(0).is_none(), ptr(&eng)), (true, 0));

        // clear_graphs forces one recapture for the next step.
        be.clear_graphs();
        be.admit_with_lora(&mut eng, &prompt(5), 4, Some("a")).unwrap();
        be.release(1);
        be.admit_with_lora(&mut eng, &prompt(6), 4, Some("b")).unwrap();
        be.step(&mut eng).unwrap();
        assert_eq!(be.step_graph_captures(), 3);
    }
}
