//! Wide prefill tiles, execution modes and the KV format of the global layers.
use super::*;
use bare_cuda::muse_glimmer_kernels::{Attention, FastProjection};
use bare_cuda::vmm::{VmmBackingMode, VmmSlab, VmmSlabConfig, VmmSlabGroup, VmmSlabStats};
use bare_cuda::{CudaDevice, CudaStream};
use bare_runtime::vmm_budget::{VmmBudgetTracker, VmmCommitGuard, VmmReservationHandle};
use sha2::{Digest, Sha256};
use std::cmp::Ordering;
use std::fs::File;
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;

/// Rows per prefill tile. Every tile reads all packed weights from DRAM once
/// (14 GB), so this bounds the bandwidth cost per token.
pub(super) const TILE_ROWS: usize = 1024;
/// Rows written to the KV rings at once. Wide tiles attend in these steps, so
/// the local rings hold only `WINDOW + RING_ROWS - 1` tokens.
pub(super) const RING_ROWS: usize = 128;

/// Prefill tiles above the narrow decode width.
pub(super) fn is_wide(rows: u32) -> bool {
    rows as usize > DRAFT_B
}

/// Rows of the next tile. Never pads: that would commit extra KV rows.
pub(super) fn tile_rows(mode: ExecMode, left: usize) -> usize {
    match (mode, left) {
        (ExecMode::Exact, 512..) => 512,
        (ExecMode::Fast, TILE_ROWS..) => TILE_ROWS,
        // Tensor Core tiles mask their unused rows.
        (ExecMode::Fast, 17..) => left,
        // Exact kernels run whole 32-row blocks, then short tails.
        (_, 32..) => left / 32 * 32,
        (_, _) => left.min(DRAFT_B),
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum WideTail {
    Skip,
    LastRow,
    AllRows,
}

/// One VMM slab per global K plane and V plane. Pointers stay valid for the
/// lifetime of the reservation; physical granules grow with the live prefix.
pub(super) struct GlobalKvStorage {
    slabs: VmmSlabGroup,
    budget: Arc<VmmBudgetTracker>,
    _reservation: Option<VmmReservationHandle>,
    charged_bytes: u64,
    committed_tokens: usize,
    format: KvFormat,
    capacity: usize,
    mode: VmmBackingMode,
}

/// Bytes of one BF16 global K or V row: two 128-wide heads.
const BF16_GLOBAL_ROW_BYTES: usize = 512;
/// Global K/V planes: one K and one V for each of the `L/4` NoPE layers.
const GLOBAL_KV_PLANES: usize = 2 * (L / 4);

/// Initial physical commit of one plane. BF16 rows occupy a contiguous prefix, so
/// demand paging can start empty. NVFP4 stores E2M1 nibbles at `[0 .. pos * 128)`
/// and E4M3 scales at `[capacity * 128 .. capacity * 128 + pos * 16)`; a prefix-only
/// commit would fault on token 0, so the whole plane is committed up front.
pub(super) fn global_kv_initial_bytes(format: KvFormat, plane_bytes: usize) -> usize {
    match format {
        KvFormat::Bf16 => 0,
        KvFormat::Nvfp4 => plane_bytes,
    }
}

/// Whether a reset may release the planes. NVFP4 keeps its scales at
/// `[capacity * 128 ..]` and never commits again, so its planes stay fully mapped.
fn global_kv_shrinks_on_reset(mode: VmmBackingMode, format: KvFormat) -> bool {
    mode == VmmBackingMode::Vmm && format == KvFormat::Bf16
}

/// Tokens a `.bssd` v2 restore writes: every full page plus the tail.
#[cfg(test)]
pub(super) fn restore_commit_tokens(
    full_pages: usize,
    page_tokens: usize,
    tail_tokens: usize,
) -> usize {
    full_pages
        .saturating_mul(page_tokens)
        .saturating_add(tail_tokens)
}

impl GlobalKvStorage {
    pub(super) fn allocate(
        device: &CudaDevice,
        format: KvFormat,
        capacity: usize,
        budget: Arc<VmmBudgetTracker>,
        stream: Option<&CudaStream>,
    ) -> Result<Self, String> {
        if capacity == 0 {
            return Err("Muse Glimmer global KV capacity must be at least 1".into());
        }
        let plane_bytes = format.plane_bytes(capacity);
        if plane_bytes == 0 {
            return Err("Muse Glimmer global KV plane is empty".into());
        }
        let initial_bytes = global_kv_initial_bytes(format, plane_bytes);
        let ordinal = device.info().map_err(|e| e.to_string())?.ordinal;
        let mut slabs = Vec::with_capacity(GLOBAL_KV_PLANES);
        for _ in 0..GLOBAL_KV_PLANES {
            slabs.push(
                VmmSlab::new(
                    device,
                    VmmSlabConfig {
                        device_ordinal: ordinal,
                        max_bytes: plane_bytes,
                        // Reserve VA only; initial physical commits go through the budget guard below.
                        initial_bytes: 0,
                        granularity_bytes: None,
                        zero_on_commit: true,
                        allow_fallback: true,
                    },
                    stream,
                )
                .map_err(|e| e.to_string())?,
            );
        }
        let mut slabs = VmmSlabGroup::new(slabs);
        let mode = slabs
            .slab(0)
            .map(|s| s.mode())
            .unwrap_or(VmmBackingMode::Vmm);
        let reservation = if mode == VmmBackingMode::Vmm {
            Some(
                budget
                    .register_reservation(slabs.stats().reserved_bytes as u64)
                    .map_err(|e| e.to_string())?,
            )
        } else {
            None
        };
        let mut charged_bytes = 0u64;
        if mode == VmmBackingMode::Vmm && initial_bytes > 0 {
            // Check and reserve budget before physical allocation so /proc/meminfo is not double-counted.
            let grown = slabs
                .ensure_all_committed_guarded(
                    initial_bytes,
                    stream,
                    |delta| budget.try_reserve_commit(delta as u64),
                    VmmCommitGuard::confirm,
                )
                .map_err(|e| e.to_string())?;
            charged_bytes = grown as u64;
        }
        let committed_tokens = if mode != VmmBackingMode::Vmm || format == KvFormat::Nvfp4 {
            capacity
        } else {
            0
        };
        Ok(Self {
            slabs,
            budget,
            _reservation: reservation,
            charged_bytes,
            committed_tokens,
            format,
            capacity,
            mode,
        })
    }

    /// Non-allocating placeholder so lane 0 can swap with the engine without a dummy slab.
    pub(super) fn empty(format: KvFormat, capacity: usize, budget: Arc<VmmBudgetTracker>) -> Self {
        Self {
            slabs: VmmSlabGroup::new(Vec::new()),
            budget,
            _reservation: None,
            charged_bytes: 0,
            committed_tokens: 0,
            format,
            capacity,
            mode: VmmBackingMode::Vmm,
        }
    }

    /// Stable `(k_ptr, v_ptr)` pairs, one per global layer.
    pub(super) fn plane_ptrs(&self) -> Vec<[u64; 2]> {
        self.slabs
            .device_ptrs()
            .as_chunks::<2>()
            .0
            .iter()
            .map(|pair| [pair[0], pair[1]])
            .collect()
    }

    pub(super) fn ensure_committed_tokens(
        &mut self,
        needed_tokens: usize,
        stream: Option<&CudaStream>,
    ) -> Result<usize, String> {
        if needed_tokens > self.capacity {
            return Err(format!(
                "Muse Glimmer global KV needs {needed_tokens} tokens, capacity is {}",
                self.capacity
            ));
        }
        if self.format == KvFormat::Nvfp4 {
            return Ok(0);
        }
        if needed_tokens <= self.committed_tokens || self.slabs.is_empty() {
            return Ok(0);
        }
        let needed_bytes = needed_tokens
            .checked_mul(BF16_GLOBAL_ROW_BYTES)
            .ok_or("Muse Glimmer global KV commit size overflow")?;
        let delta = self
            .slabs
            .ensure_all_committed_guarded(
                needed_bytes,
                stream,
                |delta| self.budget.try_reserve_commit(delta as u64),
                VmmCommitGuard::confirm,
            )
            .map_err(|e| e.to_string())?;
        self.charged_bytes += delta as u64;
        self.committed_tokens = needed_tokens;
        Ok(delta)
    }

    /// Release every BF16 granule after `stream`, which runs all work on these planes, has
    /// finished. The addresses stay reserved. Returns the bytes released.
    pub(super) fn shrink_on_reset(&mut self, stream: &CudaStream) -> Result<usize, String> {
        if !global_kv_shrinks_on_reset(self.mode, self.format) {
            return Ok(0);
        }
        stream.synchronize().map_err(|e| e.to_string())?;
        let before = self.slabs.stats().committed_bytes;
        let result = self.slabs.shrink_all_to(0);
        // A failed shrink can still have released some planes. Return those to the budget and
        // claim no rows, so that the next commit backs whatever is missing.
        let released = before.saturating_sub(self.slabs.stats().committed_bytes) as u64;
        self.charged_bytes = self.charged_bytes.saturating_sub(released);
        self.budget.record_decommit(released);
        self.committed_tokens = 0;
        result.map_err(|e| e.to_string())
    }

    pub(super) fn reserved_bytes(&self) -> usize {
        self.slabs.stats().reserved_bytes
    }
    #[cfg(test)]
    pub(super) fn committed_bytes(&self) -> usize {
        self.slabs.stats().committed_bytes
    }
    pub(super) fn stats(&self) -> VmmSlabStats {
        self.slabs.stats()
    }
    pub(super) fn mode(&self) -> VmmBackingMode {
        self.mode
    }
    pub(super) fn format(&self) -> KvFormat {
        self.format
    }
    pub(super) fn capacity(&self) -> usize {
        self.capacity
    }
    pub(super) fn budget(&self) -> &Arc<VmmBudgetTracker> {
        &self.budget
    }
}

impl Drop for GlobalKvStorage {
    fn drop(&mut self) {
        // Unmap and release granules before returning them to the budget.
        self.slabs = VmmSlabGroup::new(Vec::new());
        if self.charged_bytes > 0 {
            self.budget.record_decommit(self.charged_bytes);
            self.charged_bytes = 0;
        }
    }
}

pub(super) struct PrefillOptions {
    pub(super) mode: ExecMode,
    format: KvFormat,
    /// K and V planes of the global layers. The rings stay in the main arena.
    pub(super) global_kv: GlobalKvStorage,
    device_ordinal: i32,
}

pub(super) fn global_kv_bytes(format: KvFormat, capacity: usize) -> usize {
    2 * (L / 4) * aligned(format.plane_bytes(capacity))
}

impl PrefillOptions {
    pub(super) fn allocate(
        device: &CudaDevice,
        capacity: usize,
        budget: Arc<VmmBudgetTracker>,
        stream: Option<&CudaStream>,
    ) -> Result<Self, String> {
        let format = KvFormat::default();
        let device_ordinal = device.info().map_err(|e| e.to_string())?.ordinal;
        Ok(Self {
            mode: ExecMode::default(),
            format,
            global_kv: GlobalKvStorage::allocate(device, format, capacity, budget, stream)?,
            device_ordinal,
        })
    }
    pub(super) fn format(&self) -> KvFormat {
        self.format
    }
    /// Eager arena bytes that `MuseGlimmerConfig::arena_bytes` included for global KV.
    /// This is the 256-byte aligned plane size, not the 2 MiB VMM reservation.
    pub(super) fn global_kv_bytes(&self) -> usize {
        global_kv_bytes(self.global_kv.format(), self.global_kv.capacity())
    }
    pub(super) fn device_ordinal(&self) -> i32 {
        self.device_ordinal
    }
}

impl MuseGlimmerEngine {
    /// EXACT (the default) keeps the reference summation order. FAST may reorder
    /// sums, in the same way at every decode width. Changing the mode clears the
    /// KV cache.
    pub fn set_exec_mode(&mut self, mode: ExecMode) -> Result<(), String> {
        if mode != self.prefill.mode {
            self.reset_caches()?;
            self.drop_graphs()?;
            self.prefill.mode = mode;
        }
        Ok(())
    }

    /// Forget captured work after changing what it depends on.
    pub(super) fn drop_graphs(&mut self) -> Result<(), String> {
        self.ctx.set_current().map_err(|e| e.to_string())?;
        // A queued launch may still run.
        self.stream.synchronize().map_err(|e| e.to_string())?;
        self.graphs = Graphs::default();
        Ok(())
    }

    pub fn exec_mode(&self) -> ExecMode {
        self.prefill.mode
    }

    /// Keep the 13 global layers' KV in NVFP4 (144 rather than 512 bytes per
    /// token and plane), as in the checkpoint's quantization-aware training.
    /// Off by default because it changes the output. Clears the KV cache.
    pub fn set_nvfp4_kv(&mut self, enabled: bool) -> Result<(), String> {
        let format = if enabled {
            KvFormat::Nvfp4
        } else {
            KvFormat::Bf16
        };
        if format == self.prefill.format {
            return Ok(());
        }
        self.reset_caches()?;
        // Graphs hold the addresses of the old planes.
        self.drop_graphs()?;
        let cap = capacity(self.max_seq_len, 0.);
        let device = CudaDevice::get(self.prefill.device_ordinal()).map_err(|e| e.to_string())?;
        let budget = self.prefill.global_kv.budget().clone();
        let storage = GlobalKvStorage::allocate(&device, format, cap, budget, Some(&self.stream))?;
        let ptrs = storage.plane_ptrs();
        let mut planes = ptrs.into_iter();
        for l in self.layers.iter_mut().filter(|l| l.theta == 0.) {
            let [keys, values] = planes
                .next()
                .ok_or("Muse Glimmer global KV is missing a plane")?;
            l.keys = keys;
            l.values = values;
        }
        if planes.next().is_some() {
            return Err("Muse Glimmer global KV has extra planes".into());
        }
        self.prefill.global_kv = storage;
        self.prefill.format = format;
        let table = ring_table(&self.layers, format);
        bare_cuda::copy_to_device_sync(self.rings, &table).map_err(|e| e.to_string())?;
        Ok(())
    }

    /// Commit global KV through `needed_tokens` before a kernel or restore writes those rows.
    pub(crate) fn ensure_global_kv_committed(
        &mut self,
        needed_tokens: usize,
    ) -> Result<(), String> {
        self.prefill
            .global_kv
            .ensure_committed_tokens(needed_tokens, Some(&self.stream))?;
        Ok(())
    }

    pub(crate) fn vmm_commit_error(message: String) -> CudaError {
        CudaError {
            code: 1,
            name: "CUDA_ERROR_INVALID_VALUE".into(),
            message,
            op: "ensure_global_kv_committed",
        }
    }

    pub fn nvfp4_kv(&self) -> bool {
        self.prefill.format == KvFormat::Nvfp4
    }

    /// Run prompt tokens that need no prediction: skips the final norm, the LM
    /// head and the logits copy. `logits()` keeps its previous contents. The
    /// work is only queued; the next call that reads a result reports failures.
    pub fn prefill_tokens_no_logits(&mut self, tokens: &[u32]) -> Result<(), String> {
        self.append(tokens, false)
    }

    pub(super) fn kv_format(&self, l: &Layer) -> KvFormat {
        if l.theta == 0. {
            self.prefill.format
        } else {
            KvFormat::Bf16
        }
    }

    pub(super) fn fast(m: &Matrix, out: u64) -> FastProjection {
        FastProjection {
            weights: m.w,
            scales: m.sc,
            global: m.global,
            out,
        }
    }

    /// Project one BF16 tile through several matrices. Clobbers the quantized
    /// input scratch, which is free outside the MLP.
    pub(super) fn wide_linears(
        &self,
        x: u64,
        outs: &[(&Matrix, u64)],
        rows: u32,
    ) -> Result<(), CudaError> {
        let s = &self.stream;
        let k = outs[0].0.k as u32;
        if self.prefill.mode == ExecMode::Fast {
            let mats: Vec<_> = outs
                .iter()
                .map(|&(m, y)| (Self::fast(m, y), m.n as u32))
                .collect();
            return self
                .mg
                .fast_projections(s, x, &mats, k, rows, outs[0].0.group);
        }
        let packed = self.scratch[10];
        let step = (TILE_ROWS * I / k as usize / 32 * 32).min(rows as usize);
        for first in (0..rows as usize).step_by(step) {
            let n = step.min(rows as usize - first) as u32;
            self.mg
                .pack_wide(s, x + (first * k as usize * 2) as u64, packed, k, n)?;
            for &(m, y) in outs {
                let y = y + (first * m.n as usize * 2) as u64;
                self.mg
                    .wide_projection(s, packed, Self::fast(m, y), m.k, m.n, n, m.group)?;
            }
        }
        Ok(())
    }

    pub(super) fn wide_linear(
        &self,
        m: &Matrix,
        x: u64,
        y: u64,
        rows: u32,
    ) -> Result<(), CudaError> {
        self.wide_linears(x, &[(m, y)], rows)
    }

    /// Append K and V, then attend. `io` is `[q, k, v, gate, out]`. Up to
    /// `RING_ROWS` rows from `pos`, or the rows of the device tile. Clobbers the
    /// MLP's `up` scratch.
    pub(super) fn attend(
        &self,
        l: &Layer,
        io: [u64; 5],
        pos: Option<u32>,
        rows: u32,
    ) -> Result<(), CudaError> {
        self.attend_to(l, [l.keys, l.values], self.step, io, pos, rows)
    }

    /// `attend` with the K and V planes and the device tile of any lane.
    pub(super) fn attend_to(
        &self,
        l: &Layer,
        kv: [u64; 2],
        step: u64,
        io: [u64; 5],
        pos: Option<u32>,
        rows: u32,
    ) -> Result<(), CudaError> {
        let [q, _, _, gate, out] = io;
        let (s, mg) = (&self.stream, &self.mg);
        let format = self.kv_format(l);
        self.append_kv(l, kv, step, io, pos, rows)?;
        let a = Attention {
            q,
            keys: kv[0],
            values: kv[1],
            gate,
            out,
            partials: self.scratch[9],
            step: if pos.is_some() { 0 } else { step },
            pos: pos.unwrap_or(0) as i32,
            capacity: l.capacity as i32,
            window: if l.theta == 0. { 0 } else { WINDOW as i32 },
        };
        if self.prefill.mode == ExecMode::Fast {
            if a.step != 0 || !is_wide(rows) {
                return mg.flash_tree(s, &a, format, rows);
            }
            // Short histories do not pay for the extra partials.
            let history = if a.window == 0 {
                a.pos + rows as i32
            } else {
                a.window
            };
            let splits = if history > 4096 { 4 } else { 2 };
            return mg.flash_attention(s, &a, format, rows, splits);
        }
        // NVFP4 dequantization amortizes across rows. The specialized BF16
        // split16 remains faster on local rings. Graphs must never select
        // a kernel using the capture-time position.
        if format == KvFormat::Nvfp4 && (10..=16).contains(&rows) && (a.step != 0 || a.pos > 512) {
            return mg.gqa_tree(s, &a, format, rows);
        }
        mg.gqa_attention(s, &a, format, rows, !is_wide(rows))
    }

    pub(super) fn append_kv(
        &self,
        l: &Layer,
        [keys, values]: [u64; 2],
        tile: u64,
        io: [u64; 5],
        pos: Option<u32>,
        rows: u32,
    ) -> Result<(), CudaError> {
        let [q, k, v, ..] = io;
        let (s, mg) = (&self.stream, &self.mg);
        let cap = l.capacity;
        if self.kv_format(l) == KvFormat::Nvfp4 {
            // Normalize in place. Global layers have no rotary embedding.
            mg.qkv(s, q, k, v, k, v, 0, rows, 0., rows)?;
            let (step, pos) = pos.map_or((tile, 0), |pos| (0, pos));
            mg.pack_kv(s, k, keys, step, pos, cap, rows)?;
            return mg.pack_kv(s, v, values, step, pos, cap, rows);
        }
        match pos {
            Some(pos) => mg.qkv(s, q, k, v, keys, values, pos, cap, l.theta, rows),
            None => mg.step_qkv(s, q, k, v, keys, values, tile, cap, l.theta, rows),
        }
    }

    /// One prompt tile above the decode widths. Nothing reads the last layer's
    /// output except the prediction, so other rows stop at their K and V.
    pub(super) fn forward_wide(
        &self,
        tokens: &[u32],
        pos: u32,
        predict: bool,
    ) -> Result<(), CudaError> {
        self.forward_wide_rows(
            tokens,
            pos,
            if predict {
                WideTail::LastRow
            } else {
                WideTail::Skip
            },
        )
    }

    fn forward_wide_rows(&self, tokens: &[u32], pos: u32, tail: WideTail) -> Result<(), CudaError> {
        let rows = tokens.len() as u32;
        let [x, norm, tmp, q, k, v, gate, attn, ff, up, quant, _] = self.scratch;
        let row = |p: u64, width: usize, i: u32| p + (i as usize * width * 2) as u64;
        self.embed_prompt(tokens, pos, x, norm)?;
        for (index, l) in self.layers.iter().enumerate() {
            let is_tail = index + 1 == L;
            let full_tail = is_tail && tail == WideTail::AllRows;
            let p = &l.proj;
            if is_tail && !full_tail {
                self.wide_linears(norm, &[(&p[1], k), (&p[2], v)], rows)?;
            } else {
                let outs = [(&p[0], q), (&p[1], k), (&p[2], v), (&p[3], gate)];
                self.wide_linears(norm, &outs, rows)?;
            }
            for first in (0..rows).step_by(RING_ROWS) {
                let n = (rows - first).min(RING_ROWS as u32);
                let io = [
                    row(q, Q, first),
                    row(k, KV, first),
                    row(v, KV, first),
                    row(gate, Q, first),
                    row(attn, Q, first),
                ];
                if is_tail && !full_tail {
                    self.append_kv(l, [l.keys, l.values], 0, io, Some(pos + first), n)?;
                } else {
                    self.attend(l, io, Some(pos + first), n)?;
                }
            }
            if is_tail && !full_tail {
                break;
            }
            self.wide_linear(&p[4], attn, tmp, rows)?;
            let mut out = NormOut {
                w: l.norms[2],
                out: norm,
                centered: 1.,
                ..Default::default()
            };
            self.residual_norm(l, Branch::Attn, x, out, rows)?;
            if self.prefill.mode == ExecMode::Fast {
                self.nvfp4_mlp(l, [norm, quant, ff, up, tmp], rows)?;
            } else {
                self.exact_wide_mlp(l, [norm, quant, ff, up, tmp], rows)?;
            }
            if full_tail {
                out.w = self.norm;
                out.centered = 0.;
                out.tap = 0;
            } else {
                out.w = self.layers[index + 1].norms[0];
                if let (Some(d), Some(tap)) = (&self.draft, TAPS.iter().position(|&i| i == index)) {
                    out.tap = d.taps + (tap * H * 2) as u64;
                }
            }
            self.residual_norm(l, Branch::Mlp, x, out, rows)?;
        }
        if tail == WideTail::LastRow {
            self.last_layer_row(pos + rows - 1, rows - 1)?;
        }
        Ok(())
    }

    /// Embed prompt tokens from `pos` into `x`, with their image rows, and apply the first
    /// norm into `norm`.
    pub(super) fn embed_prompt(
        &self,
        tokens: &[u32],
        pos: u32,
        x: u64,
        norm: u64,
    ) -> Result<(), CudaError> {
        let (s, mg) = (&self.stream, &self.mg);
        let first = self.layers[0].norms[0];
        for (i, ids) in tokens.chunks(32).enumerate() {
            let mut tile = [0; 32];
            for (dst, &id) in tile.iter_mut().zip(ids) {
                *dst = text_id(id);
            }
            let out = NormOut {
                w: first,
                ..Default::default()
            };
            let (w, sc, g) = (self.embed.w, self.embed.sc, self.embed.g);
            let x = x + (i * 32 * H * 2) as u64;
            mg.embed_norm(s, 0, tile, w, sc, g, x, out, ids.len() as u32)?;
        }
        self.splice_at(x, pos as usize, tokens.len())?;
        mg.norm(
            s,
            x,
            first,
            norm,
            H as u32,
            tokens.len() as u32,
            1e-5,
            true,
            false,
        )
    }

    /// Finish the last layer and the output norm for the token at `pos`, whose hidden state
    /// is scratch row `index` and whose K and V are already cached.
    pub(super) fn last_layer_row(&self, pos: u32, index: u32) -> Result<(), CudaError> {
        let [x, norm, tmp, q, k, v, gate, attn, ..] = self.scratch;
        let l = &self.layers[L - 1];
        let at = u64::from(index) * 2 * H as u64;
        let heads = segments(&l.proj[..4], &[q, k, v, gate]);
        self.fuse(heads, H as i32, norm + at, 1)?;
        // Rewrites this row's K and V, with the same values in EXACT mode.
        self.attend(l, [q, k, v, gate, attn], Some(pos), 1)?;
        self.linear(&l.proj[4], attn, tmp, 1)?;
        self.residual_norm(l, Branch::Attn, x + at, self.mlp_input(l), 1)?;
        self.mlp(l, 1)?;
        let out = NormOut {
            w: self.norm,
            out: norm + at,
            ..Default::default()
        };
        self.residual_norm(l, Branch::Mlp, x + at, out, 1)
    }

    /// EXACT MLP of whole 32-row blocks. `io` is `[norm, quant, ff, up, out]`.
    pub(super) fn exact_wide_mlp(
        &self,
        l: &Layer,
        io: [u64; 5],
        rows: u32,
    ) -> Result<(), CudaError> {
        let [norm, quant, ff, up, out] = io;
        let (s, mg) = (&self.stream, &self.mg);
        let project = |index: usize, out| {
            let m = &l.proj[index];
            let layout = l.mlp_layout[usize::from(index == 7)];
            if layout == MlpLayout::Canonical {
                return self.packed_linear(m, quant, out, rows);
            }
            mg.striped_wide(
                s,
                quant,
                Self::fast(m, out),
                m.k as u32,
                m.n as u32,
                rows,
                layout,
                index != 7,
            )
        };
        mg.pack_int(s, norm, quant, H as u32, rows, l.inputs[0])?;
        project(5, ff)?;
        if l.inputs[1] != l.inputs[0] {
            mg.pack_int(s, norm, quant, H as u32, rows, l.inputs[1])?;
        }
        project(6, up)?;
        mg.swiglu(s, ff, up, rows)?;
        mg.pack_int(s, ff, quant, I as u32, rows, l.inputs[2])?;
        project(7, out)
    }

    /// `io` is `[norm, quant, ff, up, out]`.
    pub(super) fn nvfp4_mlp(&self, l: &Layer, io: [u64; 5], rows: u32) -> Result<(), CudaError> {
        let [norm, quant, ff, up, out] = io;
        let (s, mg) = (&self.stream, &self.mg);
        let p = &l.proj;
        let (h, i) = (H as u32, I as u32);
        let project = |m, up, k, n, layout| {
            if layout == MlpLayout::Canonical {
                return mg.fast_mlp(s, quant, m, up, k, n, rows);
            }
            mg.striped_mlp(
                s,
                quant,
                m,
                up,
                k,
                n,
                rows,
                layout,
                self.prefill.mode == ExecMode::Exact,
            )
        };
        mg.pack_nvfp4(s, norm, quant, h, rows, l.inputs[0])?;
        if l.inputs[1] == l.inputs[0] {
            let gate = Self::fast(&p[5], ff);
            project(gate, Some(Self::fast(&p[6], 0)), h, i, l.mlp_layout[0])?;
        } else {
            mg.fast_mlp(s, quant, Self::fast(&p[5], ff), None, h, i, rows)?;
            mg.pack_nvfp4(s, norm, quant, h, rows, l.inputs[1])?;
            mg.fast_mlp(s, quant, Self::fast(&p[6], up), None, h, i, rows)?;
            mg.swiglu(s, ff, up, rows)?;
        }
        mg.pack_nvfp4(s, ff, quant, i, rows, l.inputs[2])?;
        project(Self::fast(&p[7], out), None, i, h, l.mlp_layout[1])
    }
}

const DF2_MAGIC: [u8; 8] = *b"BAREDF2\0";
const DF2_VERSION: u32 = 1;
const DF2_HEADER_BYTES: usize = 64;
const TAP_ROW_BYTES: usize = TAPS.len() * H * 2;

fn baredf2_header(num_tokens: u32, top_k: u32, flags: u32) -> [u8; DF2_HEADER_BYTES] {
    let mut header = [0u8; DF2_HEADER_BYTES];
    header[..DF2_MAGIC.len()].copy_from_slice(&DF2_MAGIC);
    let fields = [
        DF2_VERSION,
        num_tokens,
        H as u32,
        TAPS.len() as u32,
        top_k,
        flags,
    ];
    for (i, value) in fields.iter().enumerate() {
        let at = DF2_MAGIC.len() + i * 4;
        header[at..at + 4].copy_from_slice(&value.to_le_bytes());
    }
    // Bytes 32..64 are reserved zeros (`[u32; 8]`).
    header
}

fn write_hashed<W: Write>(writer: &mut W, hasher: &mut Sha256, bytes: &[u8]) -> Result<(), String> {
    writer
        .write_all(bytes)
        .map_err(|e| format!("BAREDF2 write failed: {e}"))?;
    hasher.update(bytes);
    Ok(())
}

fn write_u32s<W: Write>(writer: &mut W, hasher: &mut Sha256, values: &[u32]) -> Result<(), String> {
    let mut bytes = Vec::with_capacity(values.len().min(4096) * 4);
    for chunk in values.chunks(4096) {
        bytes.clear();
        for &value in chunk {
            bytes.extend_from_slice(&value.to_le_bytes());
        }
        write_hashed(writer, hasher, &bytes)?;
    }
    Ok(())
}

fn write_f32s<W: Write>(writer: &mut W, hasher: &mut Sha256, values: &[f32]) -> Result<(), String> {
    let mut bytes = Vec::with_capacity(values.len().min(4096) * 4);
    for chunk in values.chunks(4096) {
        bytes.clear();
        for &value in chunk {
            bytes.extend_from_slice(&value.to_le_bytes());
        }
        write_hashed(writer, hasher, &bytes)?;
    }
    Ok(())
}

struct ShardMeta {
    file: String,
    num_tokens: u32,
    sha256: String,
}

/// Streams BAREDF2 v1 records into atomic shard files. Taps are staged in a
/// per-shard temporary file because the payload is columnar while capture
/// produces one record at a time.
struct ShardWriter {
    out_dir: PathBuf,
    shard_tokens: usize,
    top_k: usize,
    flags: u32,
    model_path: String,
    shard_index: u32,
    total_tokens: u64,
    token_ids: Vec<u32>,
    next_token_ids: Vec<u32>,
    seq_ids: Vec<u32>,
    pos_in_seq: Vec<u32>,
    topk_ids: Vec<u32>,
    topk_logits: Vec<f32>,
    taps_path: PathBuf,
    taps_file: BufWriter<File>,
    shards: Vec<ShardMeta>,
}

impl ShardWriter {
    fn new(
        out_dir: &Path,
        shard_tokens: usize,
        top_k: usize,
        flags: u32,
        model_path: &str,
    ) -> Result<Self, String> {
        if shard_tokens == 0 {
            return Err("--dump-shard-tokens must be at least 1".into());
        }
        if top_k > V {
            return Err(format!("--dump-top-k must be at most {V}"));
        }
        if flags & !3 != 0 {
            return Err(format!("invalid BAREDF2 flags {flags}"));
        }
        std::fs::create_dir_all(out_dir).map_err(|e| format!("{}: {e}", out_dir.display()))?;
        let taps_path = out_dir.join(".shard_000000.taps.part");
        let taps_file = BufWriter::with_capacity(
            1 << 20,
            File::create(&taps_path).map_err(|e| format!("{}: {e}", taps_path.display()))?,
        );
        Ok(Self {
            out_dir: out_dir.to_path_buf(),
            shard_tokens,
            top_k,
            flags,
            model_path: model_path.to_owned(),
            shard_index: 0,
            total_tokens: 0,
            token_ids: Vec::new(),
            next_token_ids: Vec::new(),
            seq_ids: Vec::new(),
            pos_in_seq: Vec::new(),
            topk_ids: Vec::new(),
            topk_logits: Vec::new(),
            taps_path,
            taps_file,
            shards: Vec::new(),
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn push(
        &mut self,
        token_id: u32,
        next_token_id: u32,
        seq_id: u32,
        pos_in_seq: u32,
        taps_le: &[u8],
        topk_ids: &[u32],
        topk_logits: &[f32],
    ) -> Result<(), String> {
        if taps_le.len() != TAP_ROW_BYTES {
            return Err("BAREDF2 tap row has the wrong byte length".into());
        }
        if self.top_k > 0 && (topk_ids.len() != self.top_k || topk_logits.len() != self.top_k) {
            return Err("BAREDF2 top-k row has the wrong length".into());
        }
        self.taps_file
            .write_all(taps_le)
            .map_err(|e| format!("{}: {e}", self.taps_path.display()))?;
        self.token_ids.push(token_id);
        self.next_token_ids.push(next_token_id);
        self.seq_ids.push(seq_id);
        self.pos_in_seq.push(pos_in_seq);
        if self.top_k > 0 {
            self.topk_ids.extend_from_slice(topk_ids);
            self.topk_logits.extend_from_slice(topk_logits);
        }
        self.total_tokens += 1;
        if self.token_ids.len() == self.shard_tokens {
            self.finalize_shard()?;
        }
        Ok(())
    }

    fn finalize_shard(&mut self) -> Result<(), String> {
        let num_tokens = self.token_ids.len();
        if num_tokens == 0 {
            return Ok(());
        }
        self.taps_file
            .flush()
            .map_err(|e| format!("{}: {e}", self.taps_path.display()))?;
        let part_path = self
            .out_dir
            .join(format!("shard_{:06}.dflash2.part", self.shard_index));
        let final_name = format!("shard_{:06}.dflash2", self.shard_index);
        let final_path = self.out_dir.join(&final_name);
        let file = File::create(&part_path).map_err(|e| format!("{}: {e}", part_path.display()))?;
        let mut out = BufWriter::with_capacity(1 << 20, file);
        let mut hasher = Sha256::new();
        let header = baredf2_header(
            u32::try_from(num_tokens).map_err(|_| "BAREDF2 shard too large")?,
            u32::try_from(self.top_k).map_err(|_| "BAREDF2 top_k too large")?,
            self.flags,
        );
        write_hashed(&mut out, &mut hasher, &header)?;
        write_u32s(&mut out, &mut hasher, &self.token_ids)?;
        write_u32s(&mut out, &mut hasher, &self.next_token_ids)?;
        write_u32s(&mut out, &mut hasher, &self.seq_ids)?;
        write_u32s(&mut out, &mut hasher, &self.pos_in_seq)?;
        let mut taps_in = BufReader::new(
            File::open(&self.taps_path)
                .map_err(|e| format!("{}: {e}", self.taps_path.display()))?,
        );
        let mut buffer = vec![0u8; 1 << 20];
        loop {
            let n = taps_in
                .read(&mut buffer)
                .map_err(|e| format!("{}: {e}", self.taps_path.display()))?;
            if n == 0 {
                break;
            }
            write_hashed(&mut out, &mut hasher, &buffer[..n])?;
        }
        if self.top_k > 0 {
            write_u32s(&mut out, &mut hasher, &self.topk_ids)?;
            write_f32s(&mut out, &mut hasher, &self.topk_logits)?;
        }
        out.flush()
            .map_err(|e| format!("{}: {e}", part_path.display()))?;
        drop(out);
        std::fs::rename(&part_path, &final_path)
            .map_err(|e| format!("{}: {e}", final_path.display()))?;
        let sha256 = format!("{:x}", hasher.finalize());
        self.shards.push(ShardMeta {
            file: final_name,
            num_tokens: num_tokens as u32,
            sha256,
        });
        self.token_ids.clear();
        self.next_token_ids.clear();
        self.seq_ids.clear();
        self.pos_in_seq.clear();
        self.topk_ids.clear();
        self.topk_logits.clear();
        self.shard_index += 1;
        self.taps_file = BufWriter::with_capacity(
            1 << 20,
            File::create(&self.taps_path)
                .map_err(|e| format!("{}: {e}", self.taps_path.display()))?,
        );
        Ok(())
    }

    fn finish(mut self) -> Result<u64, String> {
        if !self.token_ids.is_empty() {
            self.finalize_shard()?;
        }
        if self.total_tokens == 0 {
            return Err("no tokens to dump".into());
        }
        let mode = if self.flags & 1 != 0 { "fast" } else { "exact" };
        let kv_format = if self.flags & 2 != 0 { "nvfp4" } else { "bf16" };
        let shards: Vec<serde_json::Value> = self
            .shards
            .iter()
            .map(|s| {
                serde_json::json!({
                    "file": s.file,
                    "num_tokens": s.num_tokens,
                    "sha256": s.sha256,
                })
            })
            .collect();
        let manifest = serde_json::json!({
            "format": "BAREDF2",
            "version": DF2_VERSION,
            "mode": mode,
            "kv_format": kv_format,
            "logits_kind": "post_softcap_fp32",
            "model_path": self.model_path,
            "taps": TAPS,
            "hidden_size": H,
            "top_k": self.top_k,
            "shard_tokens": self.shard_tokens,
            "total_tokens": self.total_tokens,
            "shards": shards,
        });
        let text = serde_json::to_string_pretty(&manifest)
            .map_err(|e| format!("BAREDF2 manifest: {e}"))?
            + "\n";
        let part_path = self.out_dir.join("manifest.json.part");
        let final_path = self.out_dir.join("manifest.json");
        std::fs::write(&part_path, text).map_err(|e| format!("{}: {e}", part_path.display()))?;
        std::fs::rename(&part_path, &final_path)
            .map_err(|e| format!("{}: {e}", final_path.display()))?;
        Ok(self.total_tokens)
    }
}

impl Drop for ShardWriter {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.taps_path);
    }
}

fn select_top_k(
    logits: &[f32],
    top_k: usize,
    scratch: &mut Vec<(f32, u32)>,
    ids: &mut Vec<u32>,
    values: &mut Vec<f32>,
) {
    ids.clear();
    values.clear();
    if top_k == 0 {
        return;
    }
    scratch.clear();
    scratch.extend(
        logits
            .iter()
            .copied()
            .enumerate()
            .map(|(i, v)| (v, i as u32)),
    );
    let cmp = |a: &(f32, u32), b: &(f32, u32)| match b.0.total_cmp(&a.0) {
        Ordering::Equal => a.1.cmp(&b.1),
        order => order,
    };
    if top_k < scratch.len() {
        scratch.select_nth_unstable_by(top_k - 1, cmp);
        scratch.truncate(top_k);
    }
    scratch.sort_unstable_by(cmp);
    ids.extend(scratch.iter().map(|&(_, id)| id));
    values.extend(scratch.iter().map(|&(value, _)| value));
}

impl MuseGlimmerEngine {
    /// Format and atomically write a complete BAREDF2 v1 dump from already
    /// captured records. `taps_bf16` is row-major `[N, 5, 6656]` BF16 bits.
    #[allow(clippy::too_many_arguments)]
    pub fn write_baredf2_dump(
        out_dir: &Path,
        token_ids: &[u32],
        next_token_ids: &[u32],
        seq_ids: &[u32],
        pos_in_seq: &[u32],
        taps_bf16: &[u16],
        topk_ids: &[u32],
        topk_logits: &[f32],
        top_k: usize,
        shard_tokens: usize,
        flags: u32,
        model_path: &str,
    ) -> Result<u64, String> {
        let n = token_ids.len();
        if n == 0 {
            return Err("no tokens to dump".into());
        }
        if next_token_ids.len() != n || seq_ids.len() != n || pos_in_seq.len() != n {
            return Err("BAREDF2 per-token arrays have different lengths".into());
        }
        if taps_bf16.len() != n * TAPS.len() * H {
            return Err("BAREDF2 taps array has the wrong length".into());
        }
        if top_k > 0 && (topk_ids.len() != n * top_k || topk_logits.len() != n * top_k) {
            return Err("BAREDF2 top-k arrays have the wrong length".into());
        }
        if top_k == 0 && (!topk_ids.is_empty() || !topk_logits.is_empty()) {
            return Err("BAREDF2 top-k arrays must be empty when top_k is zero".into());
        }
        let mut writer = ShardWriter::new(out_dir, shard_tokens, top_k, flags, model_path)?;
        let mut tap_bytes = vec![0u8; TAP_ROW_BYTES];
        let empty_u32: [u32; 0] = [];
        let empty_f32: [f32; 0] = [];
        for i in 0..n {
            let taps = &taps_bf16[i * TAPS.len() * H..(i + 1) * TAPS.len() * H];
            for (dst, &value) in tap_bytes.as_chunks_mut::<2>().0.iter_mut().zip(taps) {
                *dst = value.to_le_bytes();
            }
            let (ids, logits) = if top_k > 0 {
                (
                    &topk_ids[i * top_k..(i + 1) * top_k],
                    &topk_logits[i * top_k..(i + 1) * top_k],
                )
            } else {
                (&empty_u32[..], &empty_f32[..])
            };
            writer.push(
                token_ids[i],
                next_token_ids[i],
                seq_ids[i],
                pos_in_seq[i],
                &tap_bytes,
                ids,
                logits,
            )?;
        }
        writer.finish()
    }

    /// Teacher-force sequences from `next_sequence`, writing BAREDF2 v1 shards
    /// and `manifest.json` into `out_dir`. Requires a loaded DFlash-2 assistant
    /// because its `taps` buffer receives the five target layers during wide
    /// prefill. Each sequence resets the KV cache.
    pub fn prefill_and_dump_dflash_features(
        &mut self,
        out_dir: &Path,
        next_sequence: &mut dyn FnMut() -> Result<Option<Vec<u32>>, String>,
        shard_tokens: usize,
        top_k: usize,
        model_path: &str,
    ) -> Result<u64, String> {
        let taps_ptr = self
            .draft
            .as_ref()
            .ok_or("--dump-dflash-features requires a DFlash-2 assistant (--drafter dflash2)")?
            .taps;
        if shard_tokens == 0 {
            return Err("--dump-shard-tokens must be at least 1".into());
        }
        if top_k > V {
            return Err(format!("--dump-top-k must be at most {V}"));
        }
        self.ctx.set_current().map_err(|e| e.to_string())?;
        let flags =
            u32::from(self.exec_mode() == ExecMode::Fast) | (u32::from(self.nvfp4_kv()) << 1);
        let mut writer = ShardWriter::new(out_dir, shard_tokens, top_k, flags, model_path)?;
        let mut seq_id: u32 = 0;
        let mut tap_buf = vec![0u8; TILE_ROWS * TAP_ROW_BYTES];
        let head_batch = if self.prefill.mode == ExecMode::Fast {
            VERIFY_B
        } else {
            DRAFT_B
        };
        let mut logits_host = vec![0f32; DRAFT_B * V];
        let mut topk_scratch: Vec<(f32, u32)> = Vec::with_capacity(V);
        let mut topk_ids = Vec::with_capacity(top_k);
        let mut topk_logits = Vec::with_capacity(top_k);
        while let Some(ids) = next_sequence()? {
            if ids.is_empty() {
                continue;
            }
            if ids.len() > self.max_seq_len {
                return Err(format!(
                    "sequence length {} exceeds max context {}",
                    ids.len(),
                    self.max_seq_len
                ));
            }
            if let Some(&id) = ids.iter().find(|&&id| id as usize >= V) {
                return Err(format!("invalid Muse Glimmer token {id}"));
            }
            self.reset_caches()?;
            self.ensure_global_kv_committed(ids.len())?;
            let mut offset = 0;
            while offset < ids.len() {
                let width = tile_rows(self.prefill.mode, ids.len() - offset);
                let pos = offset;
                let chunk = &ids[offset..offset + width];
                let wide = is_wide(width as u32);
                let settle = self
                    .begin(pos, if wide { &[] } else { chunk })
                    .map_err(|e| e.to_string())?;
                if settle > 0 {
                    self.settle(settle).map_err(|e| e.to_string())?;
                }
                if wide {
                    self.forward_wide_rows(chunk, pos as u32, WideTail::AllRows)
                        .map_err(|e| e.to_string())?;
                } else {
                    self.forward(Some(pos), width as u32)
                        .map_err(|e| e.to_string())?;
                }
                bare_cuda::copy_from_device_on_stream(
                    &mut tap_buf[..width * TAP_ROW_BYTES],
                    taps_ptr,
                    &self.stream,
                )
                .map_err(|e| e.to_string())?;
                for first in (0..width).step_by(head_batch) {
                    let rows = head_batch.min(width - first);
                    self.output(first, rows as u32).map_err(|e| e.to_string())?;
                    for sub in (0..rows).step_by(DRAFT_B) {
                        let count = DRAFT_B.min(rows - sub);
                        self.mg
                            .logits(
                                &self.stream,
                                self.scratch[11] + (sub * V * 2) as u64,
                                self.device_logits,
                                (count * V) as u32,
                            )
                            .map_err(|e| e.to_string())?;
                        let bytes = unsafe {
                            std::slice::from_raw_parts_mut(
                                logits_host.as_mut_ptr().cast::<u8>(),
                                count * V * 4,
                            )
                        };
                        bare_cuda::copy_from_device_on_stream(
                            bytes,
                            self.device_logits,
                            &self.stream,
                        )
                        .map_err(|e| e.to_string())?;
                        for (r, logits) in logits_host[..count * V]
                            .as_chunks::<V>()
                            .0
                            .iter()
                            .enumerate()
                        {
                            let logits: &[f32] = logits;
                            let row = first + sub + r;
                            let next_token_id = crate::engine::argmax_f32(logits) as u32;
                            if top_k > 0 {
                                select_top_k(
                                    logits,
                                    top_k,
                                    &mut topk_scratch,
                                    &mut topk_ids,
                                    &mut topk_logits,
                                );
                            }
                            writer.push(
                                chunk[row],
                                next_token_id,
                                seq_id,
                                (pos + row) as u32,
                                &tap_buf[row * TAP_ROW_BYTES..(row + 1) * TAP_ROW_BYTES],
                                &topk_ids,
                                &topk_logits,
                            )?;
                        }
                    }
                }
                offset += width;
            }
            seq_id = seq_id.checked_add(1).ok_or("too many sequences")?;
        }
        let total = writer.finish()?;
        self.reset_caches()?;
        Ok(total)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn load(capacity: usize, assistant: bool) -> MuseGlimmerEngine {
        let dir = std::env::var_os("MUSE_GLIMMER_DIR").unwrap();
        let ctx = CudaContext::primary(&bare_cuda::CudaDevice::get(0).unwrap()).unwrap();
        let guard = MemoryGuard::new(Default::default());
        if !assistant {
            return MuseGlimmerEngine::load(Path::new(&dir), ctx, &guard, capacity).unwrap();
        }
        let a = std::env::var_os("MUSE_GLIMMER_ASSISTANT").unwrap();
        let (dir, a) = (Path::new(&dir), Path::new(&a));
        MuseGlimmerEngine::load_with_dflash2(dir, ctx, &guard, capacity, a, 0).unwrap()
    }

    fn prompt(n: usize) -> Vec<u32> {
        (0..n as u32).map(|i| (i * 131 + 43) % 190111).collect()
    }

    /// Every K and V byte a later token can read.
    fn kv(e: &MuseGlimmerEngine) -> Vec<u8> {
        e.stream.synchronize().unwrap();
        let mut live = Vec::new();
        for l in &e.layers {
            let (format, cap) = (e.kv_format(l), l.capacity as usize);
            let first = if l.theta == 0. {
                0
            } else {
                (e.pos() + 1).saturating_sub(WINDOW)
            };
            for ptr in [l.keys, l.values] {
                let mut plane = vec![0; format.plane_bytes(cap)];
                bare_cuda::copy_from_device_sync(&mut plane, ptr).unwrap();
                for pos in first..e.pos() {
                    for (offset, n) in format.slot_parts(pos % cap, cap) {
                        live.extend_from_slice(&plane[offset..offset + n]);
                    }
                }
            }
        }
        live
    }

    #[test]
    #[ignore = "requires GB10 and MUSE_GLIMMER_DIR"]
    fn muse_glimmer_exact_wide_prefill_is_bit_identical_at_every_boundary() {
        const LENGTHS: [usize; 14] = [1, 7, 8, 15, 16, 31, 32, 33, 64, 127, 128, 129, 2048, 2100];
        let prompt = prompt(2101);
        let mut e = load(2110, false);
        for nvfp4 in [false, true] {
            e.set_nvfp4_kv(nvfp4).unwrap();
            for n in LENGTHS {
                // The decode kernels, one or eight rows at a time.
                let mut reference = Vec::new();
                for step in [1, 8] {
                    if step == 1 && n > 129 {
                        continue;
                    }
                    e.reset_caches().unwrap();
                    for tile in prompt[..n].chunks(step) {
                        e.prefill(tile).unwrap();
                    }
                    let logits = e.logits().to_vec();
                    let cache = kv(&e);
                    e.decode_step(prompt[n]).unwrap();
                    let state = (logits, cache, e.logits().to_vec());
                    if !reference.is_empty() {
                        assert!(reference[0] == state, "short tiles differ at {n}");
                    }
                    reference.push(state);
                }
                let (logits, cache, next) = &reference[0];
                e.reset_caches().unwrap();
                e.prefill(&prompt[..n]).unwrap();
                assert!(e.logits() == logits, "logits differ at {n}, nvfp4={nvfp4}");
                assert!(kv(&e) == *cache, "KV differs at {n}, nvfp4={nvfp4}");
                e.decode_step(prompt[n]).unwrap();
                assert!(e.logits() == next, "decode differs at {n}, nvfp4={nvfp4}");
                // Without logits: same KV, and the old logits stay readable.
                e.reset_caches().unwrap();
                e.prefill_tokens_no_logits(&prompt[..n]).unwrap();
                assert_eq!(e.pos(), n);
                assert!(e.logits() == next);
                assert!(kv(&e) == *cache, "tail skip differs at {n}, nvfp4={nvfp4}");
                e.decode_step(prompt[n]).unwrap();
                assert!(e.logits() == next, "tail skip decode differs at {n}");
            }
        }
        assert!(e.prefill_tokens_no_logits(&[]).is_err());
        assert!(e.prefill_tokens_no_logits(&[V as u32]).is_err());
    }

    #[test]
    #[ignore = "requires GB10, MUSE_GLIMMER_DIR and MUSE_GLIMMER_ASSISTANT"]
    fn muse_glimmer_switches_modes_on_one_packed_model() {
        let mut e = load(256, true);
        let ids = prompt(97);
        let mut run = |mode| {
            e.set_exec_mode(mode).unwrap();
            e.reset_caches().unwrap();
            let mut token = e.prefill(&ids).unwrap();
            let mut tokens = vec![token];
            for _ in 0..24 {
                token = e.greedy_step(token, 64).unwrap();
                tokens.push(token);
            }
            tokens
        };
        let exact = run(ExecMode::Exact);
        let fast = run(ExecMode::Fast);
        assert_eq!(fast, run(ExecMode::Fast));
        assert_eq!(exact, run(ExecMode::Exact));
    }

    #[test]
    #[ignore = "requires GB10, MUSE_GLIMMER_DIR and MUSE_GLIMMER_ASSISTANT"]
    fn muse_glimmer_modes_keep_dflash_lossless() {
        let prompt = prompt(2100);
        let mut e = load(2180, true);
        for (mode, nvfp4) in [
            (ExecMode::Exact, false),
            (ExecMode::Exact, true),
            (ExecMode::Fast, false),
            (ExecMode::Fast, true),
        ] {
            e.set_exec_mode(mode).unwrap();
            e.set_nvfp4_kv(nvfp4).unwrap();
            assert_eq!((e.exec_mode(), e.nvfp4_kv()), (mode, nvfp4));
            for n in [40, 2100] {
                e.reset_caches().unwrap();
                let mut plain = vec![e.prefill(&prompt[..n]).unwrap()];
                for i in 0..48 {
                    plain.push(e.decode_step(plain[i]).unwrap());
                }
                e.reset_caches().unwrap();
                assert_eq!(e.prefill(&prompt[..n]).unwrap(), plain[0]);
                for i in 0..48 {
                    let id = e.greedy_step(plain[i], 48 - i).unwrap();
                    assert_eq!(id, plain[i + 1], "{mode:?} nvfp4={nvfp4} n={n} at {i}");
                }
            }
        }
    }
    /// Compare next-token distributions on identical teacher-forced continuations.
    /// Input is one whitespace-separated sequence of token IDs per line.
    #[test]
    #[ignore = "requires GB10, MUSE_GLIMMER_DIR and MUSE_QUALITY_IDS"]
    fn muse_glimmer_teacher_forced_quality() {
        let data = std::fs::read_to_string(std::env::var_os("MUSE_QUALITY_IDS").unwrap()).unwrap();
        let mut e = load(4200, false);
        for nvfp4 in [false, true] {
            e.set_nvfp4_kv(nvfp4).unwrap();
            for (case, line) in data.lines().enumerate() {
                let ids: Vec<u32> = line
                    .split_whitespace()
                    .map(|x| x.parse().unwrap())
                    .collect();
                let (prefix, tail) = ids.split_at(ids.len() - 65);
                let mut run = |mode| {
                    e.set_exec_mode(mode).unwrap();
                    e.reset_caches().unwrap();
                    e.prefill(prefix).unwrap();
                    tail[..64]
                        .iter()
                        .map(|&id| {
                            e.decode_step(id).unwrap();
                            e.logits().to_vec()
                        })
                        .collect::<Vec<_>>()
                };
                let exact = run(ExecMode::Exact);
                let fast = run(ExecMode::Fast);
                let mut totals = [0.0; 4];
                for ((x, y), &target) in exact.iter().zip(&fast).zip(&tail[1..]) {
                    let log_z = |v: &[f32]| {
                        let top = v.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
                        top + v.iter().map(|&a| (a as f64 - top).exp()).sum::<f64>().ln()
                    };
                    let (a, b) = (log_z(x), log_z(y));
                    totals[0] += a - x[target as usize] as f64;
                    totals[1] += b - y[target as usize] as f64;
                    for (&u, &v) in x.iter().zip(y) {
                        let (u, v) = (u as f64, v as f64);
                        totals[2] += (u - v).abs() / x.len() as f64;
                        totals[3] += (u - a).exp() * ((u - a) - (v - b));
                    }
                }
                assert!(totals.iter().all(|v| v.is_finite()));
                println!(
                    "QUALITY nvfp4={nvfp4} case={case} {:?}",
                    totals.map(|v| v / 64.0)
                );
            }
        }
    }

    #[test]
    #[ignore = "requires GB10, MUSE_GLIMMER_DIR and MUSE_GLIMMER_ASSISTANT"]
    fn muse_glimmer_dump_dflash_features_gpu_parity() {
        use std::time::Instant;
        let docs: Vec<Vec<u32>> = (0..2)
            .map(|d| {
                (0..128u32)
                    .map(|i| (43 + 131 * i + 997 * d) % 190_000)
                    .collect()
            })
            .collect();
        let mut engine = load(512, true);
        engine.set_exec_mode(ExecMode::Fast).unwrap();
        let out_dir = std::env::temp_dir().join(format!("bare-dump-gpu-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&out_dir);
        let taps = engine.draft.as_ref().unwrap().taps;

        // Reference: normal DFlash-2 prefill taps, greedy output and last logits.
        let mut expected_taps = Vec::new();
        let mut expected_last = Vec::new();
        let mut expected_logits = Vec::new();
        for doc in &docs {
            engine.reset_caches().unwrap();
            expected_last.push(engine.prefill(doc).unwrap());
            expected_logits.push(engine.logits().to_vec());
            let mut bytes = vec![0u8; doc.len() * TAP_ROW_BYTES];
            bare_cuda::copy_from_device_on_stream(&mut bytes, taps, &engine.stream).unwrap();
            expected_taps.extend_from_slice(&bytes);
        }

        let mut iter = docs.clone().into_iter();
        let mut next_sequence = || -> Result<Option<Vec<u32>>, String> { Ok(iter.next()) };
        let started = Instant::now();
        let total = engine
            .prefill_and_dump_dflash_features(&out_dir, &mut next_sequence, 192, 16, "gpu-test")
            .unwrap();
        let elapsed = started.elapsed();
        assert_eq!(total, 256);
        let tok_s = total as f64 / elapsed.as_secs_f64();
        println!(
            "GPU_DUMP total={total} elapsed_ms={:.1} tok_s={tok_s:.2}",
            elapsed.as_secs_f64() * 1000.
        );

        let manifest: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(out_dir.join("manifest.json")).unwrap())
                .unwrap();
        assert_eq!(manifest["format"], "BAREDF2");
        assert_eq!(manifest["version"], 1);
        assert_eq!(manifest["mode"], "fast");
        assert_eq!(manifest["kv_format"], "bf16");
        assert_eq!(manifest["logits_kind"], "post_softcap_fp32");
        assert_eq!(manifest["taps"], serde_json::json!([1, 13, 25, 37, 49]));
        assert_eq!(manifest["hidden_size"], H);
        assert_eq!(manifest["top_k"], 16);
        assert_eq!(manifest["shard_tokens"], 192);
        assert_eq!(manifest["total_tokens"], 256);

        let (mut token_ids, mut next_ids, mut seq_ids, mut positions) =
            (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        let mut taps_out = Vec::new();
        let mut topk_ids = Vec::new();
        let mut topk_logits = Vec::new();
        let shards = manifest["shards"].as_array().unwrap();
        assert_eq!(shards.len(), 2);
        let mut shard_total = 0usize;
        for shard in shards {
            let path = out_dir.join(shard["file"].as_str().unwrap());
            let bytes = std::fs::read(&path).unwrap();
            let sha = format!("{:x}", Sha256::digest(&bytes));
            assert_eq!(sha, shard["sha256"].as_str().unwrap());
            assert_eq!(&bytes[..8], b"BAREDF2\0");
            assert_eq!(&bytes[32..64], &[0u8; 32]);
            let version = u32::from_le_bytes(bytes[8..12].try_into().unwrap());
            let n = u32::from_le_bytes(bytes[12..16].try_into().unwrap()) as usize;
            let hidden = u32::from_le_bytes(bytes[16..20].try_into().unwrap()) as usize;
            let num_taps = u32::from_le_bytes(bytes[20..24].try_into().unwrap()) as usize;
            let top_k = u32::from_le_bytes(bytes[24..28].try_into().unwrap()) as usize;
            let flags = u32::from_le_bytes(bytes[28..32].try_into().unwrap());
            assert_eq!((version, hidden, num_taps, top_k, flags), (1, H, 5, 16, 1));
            assert_eq!(n, shard["num_tokens"].as_u64().unwrap() as usize);
            shard_total += n;
            let record_bytes = 4 * 4 + TAPS.len() * H * 2 + top_k * 4 * 2;
            assert_eq!(bytes.len(), DF2_HEADER_BYTES + n * record_bytes);
            let mut at = DF2_HEADER_BYTES;
            for _ in 0..n {
                token_ids.push(u32::from_le_bytes(bytes[at..at + 4].try_into().unwrap()));
                at += 4;
            }
            for _ in 0..n {
                next_ids.push(u32::from_le_bytes(bytes[at..at + 4].try_into().unwrap()));
                at += 4;
            }
            for _ in 0..n {
                seq_ids.push(u32::from_le_bytes(bytes[at..at + 4].try_into().unwrap()));
                at += 4;
            }
            for _ in 0..n {
                positions.push(u32::from_le_bytes(bytes[at..at + 4].try_into().unwrap()));
                at += 4;
            }
            let tap_bytes = n * TAP_ROW_BYTES;
            taps_out.extend_from_slice(&bytes[at..at + tap_bytes]);
            at += tap_bytes;
            for _ in 0..n * top_k {
                topk_ids.push(u32::from_le_bytes(bytes[at..at + 4].try_into().unwrap()));
                at += 4;
            }
            for _ in 0..n * top_k {
                topk_logits.push(f32::from_le_bytes(bytes[at..at + 4].try_into().unwrap()));
                at += 4;
            }
            assert_eq!(at, bytes.len());
        }
        assert_eq!(shard_total, 256);
        let flat_docs: Vec<u32> = docs.iter().flatten().copied().collect();
        assert_eq!(token_ids, flat_docs);
        assert_eq!(next_ids[127], expected_last[0]);
        assert_eq!(next_ids[255], expected_last[1]);
        assert!(next_ids.iter().all(|&id| id < V as u32));
        let mut ref_scratch = Vec::with_capacity(V);
        let (mut ref_ids, mut ref_values) = (Vec::new(), Vec::new());
        for (doc, last_row) in [127usize, 255].into_iter().enumerate() {
            select_top_k(
                &expected_logits[doc],
                16,
                &mut ref_scratch,
                &mut ref_ids,
                &mut ref_values,
            );
            assert_eq!(ref_ids[0], expected_last[doc]);
            assert_eq!(next_ids[last_row], expected_last[doc]);
            let base = last_row * 16;
            let got_ids = &topk_ids[base..base + 16];
            let got_values = &topk_logits[base..base + 16];
            let expected_values: Vec<f32> = got_ids
                .iter()
                .map(|&id| expected_logits[doc][id as usize])
                .collect();
            let dot: f64 = got_values
                .iter()
                .zip(&expected_values)
                .map(|(&a, &b)| f64::from(a) * f64::from(b))
                .sum();
            let na: f64 = got_values
                .iter()
                .map(|&a| f64::from(a) * f64::from(a))
                .sum::<f64>()
                .sqrt();
            let nb: f64 = expected_values
                .iter()
                .map(|&b| f64::from(b) * f64::from(b))
                .sum::<f64>()
                .sqrt();
            let cosine = dot / (na * nb);
            assert!(cosine > 0.99999, "last-token logits cosine {cosine}");
            println!(
                "GPU_DUMP doc={doc} last_topk_cosine={cosine:.9} greedy={} matches={}",
                next_ids[last_row],
                next_ids[last_row] == expected_last[doc]
            );
        }
        assert_eq!(seq_ids, [vec![0u32; 128], vec![1u32; 128]].concat());
        let expected_pos: Vec<u32> = (0..128u32).chain(0..128u32).collect();
        assert_eq!(positions, expected_pos);
        assert_eq!(taps_out.len(), expected_taps.len());
        let differing_bits: usize = expected_taps
            .iter()
            .zip(&taps_out)
            .map(|(a, b)| (a ^ b).count_ones() as usize)
            .sum();
        assert_eq!(differing_bits, 0, "target taps differ from normal prefill");
        println!("GPU_DUMP taps_bit_differences={differing_bits} cosine=1.0000");
        for (token, &next_id) in next_ids.iter().enumerate() {
            let base = token * 16;
            assert_eq!(topk_ids[base], next_id);
            for rank in 1..16 {
                assert!(topk_ids[base + rank] < V as u32);
                assert!(topk_logits[base + rank] <= topk_logits[base + rank - 1]);
            }
            assert!(topk_logits[base].is_finite() && topk_logits[base].abs() <= 20.0001);
        }
        std::fs::remove_dir_all(&out_dir).unwrap();
    }

    fn test_budget() -> Arc<VmmBudgetTracker> {
        use bare_runtime::mem_guard::MemoryGuardConfig;
        use bare_runtime::vmm_budget::VmmBudgetPolicy;
        Arc::new(
            VmmBudgetTracker::new(VmmBudgetPolicy::from_guard_config(
                &MemoryGuardConfig::default(),
                0,
            ))
            .unwrap(),
        )
    }

    #[test]
    fn muse_global_kv_commit_bytes_policy() {
        use crate::kv_slab::{align_up_granule, DEFAULT_VMM_GRANULE_BYTES};
        let cap = 4096;
        let bf16_plane = KvFormat::Bf16.plane_bytes(cap);
        let nvfp4_plane = KvFormat::Nvfp4.plane_bytes(cap);
        assert_eq!(global_kv_initial_bytes(KvFormat::Bf16, bf16_plane), 0);
        assert_eq!(
            global_kv_initial_bytes(KvFormat::Nvfp4, nvfp4_plane),
            nvfp4_plane
        );
        // NVFP4 scales sit at capacity*128, so token 0 already touches the end of the plane.
        let scale = KvFormat::Nvfp4.slot_parts(0, cap)[1];
        assert_eq!(scale, (cap * 128, 16));
        assert!(scale.0 + scale.1 <= nvfp4_plane);

        let needed_tokens = 100;
        let needed_bytes = needed_tokens * BF16_GLOBAL_ROW_BYTES;
        assert_eq!(needed_bytes, 100 * 512);
        let committed = align_up_granule(needed_bytes, DEFAULT_VMM_GRANULE_BYTES).unwrap();
        assert_eq!(committed, DEFAULT_VMM_GRANULE_BYTES);
        assert!(committed >= needed_bytes);

        let budget = test_budget();
        let mut empty = GlobalKvStorage::empty(KvFormat::Bf16, cap, budget.clone());
        assert!(empty.plane_ptrs().is_empty());
        assert_eq!(empty.committed_bytes(), 0);
        assert_eq!(
            empty.ensure_committed_tokens(needed_tokens, None).unwrap(),
            0
        );
        assert!(empty.ensure_committed_tokens(cap + 1, None).is_err());
        let mut nvfp4 = GlobalKvStorage::empty(KvFormat::Nvfp4, cap, budget);
        assert_eq!(nvfp4.ensure_committed_tokens(1, None).unwrap(), 0);
        assert_eq!(nvfp4.format(), KvFormat::Nvfp4);
        let _ = (
            empty.reserved_bytes(),
            empty.stats(),
            empty.mode(),
            empty.budget(),
        );
    }

    #[test]
    fn muse_global_kv_shrinks_only_demand_paged_bf16() {
        use VmmBackingMode::{EagerFallbackDisabled, EagerFallbackUnsupported, Vmm};
        assert!(global_kv_shrinks_on_reset(Vmm, KvFormat::Bf16));
        // The scales of token 0 are near the end of the plane.
        assert!(!global_kv_shrinks_on_reset(Vmm, KvFormat::Nvfp4));
        for mode in [EagerFallbackDisabled, EagerFallbackUnsupported] {
            for format in [KvFormat::Bf16, KvFormat::Nvfp4] {
                assert!(!global_kv_shrinks_on_reset(mode, format));
            }
        }
        // Only a format that starts empty can be committed again on demand.
        for format in [KvFormat::Bf16, KvFormat::Nvfp4] {
            let starts_empty = global_kv_initial_bytes(format, format.plane_bytes(4096)) == 0;
            assert_eq!(global_kv_shrinks_on_reset(Vmm, format), starts_empty);
        }
    }

    #[test]
    fn muse_global_kv_bytes_match_arena_without_vmm_rounding() {
        use crate::kv_slab::{align_up_granule, DEFAULT_VMM_GRANULE_BYTES};
        let cfg = MuseGlimmerConfig::default();
        let max_seq_len = 4096;
        let cap = capacity(max_seq_len, 0.);
        let eager = global_kv_bytes(KvFormat::Bf16, cap);
        let arena = cfg.arena_bytes(max_seq_len).unwrap();
        assert!(eager > 0 && arena > eager);
        let without_global = arena - eager;
        assert_eq!(without_global + eager, arena);

        let plane = KvFormat::Bf16.plane_bytes(cap);
        let reserved = 2 * (L / 4) * align_up_granule(plane, DEFAULT_VMM_GRANULE_BYTES).unwrap();
        assert!(reserved >= eager);
        // Subtracting the 2 MiB reservation from the eager arena would under-count or underflow.
        if reserved > eager {
            assert_ne!(arena - reserved.min(arena), without_global);
        }
        let nvfp4 = global_kv_bytes(KvFormat::Nvfp4, cap);
        assert!(nvfp4 < eager);
        assert_eq!(restore_commit_tokens(2, 64, 17), 145);
        assert_eq!(restore_commit_tokens(0, 64, 5), 5);
    }
}
