use super::*;
use crate::codrafter::WorkspaceSuffixIndex;
use crate::engine::{argmax_f32, compute_prefix_reuse_len};
use crate::lookup::SuffixLookup;
use crate::qwen3_moe::{run_copy_tasks, upload_bytes, upload_f32, CopyTask};
use crate::xray::{Proposal, Source, Tap};
use crate::{BareModelEngine, ExecMode};
use bare_cuda::muse_glimmer_kernels::{
    Begin, GateUp, KvFormat, MlpLayout, MuseGlimmerKernels, NormOut, Projection, Ring, Segments,
    Step, STEP_ROWS,
};
use bare_cuda::vmm::{vmm_disabled_by_env, vmm_shrink_enabled_by_env, VmmSlabStats};
use bare_cuda::{CudaContext, CudaDevice, CudaError, CudaGraphExec, CudaStream, DeviceBuffer};
use bare_runtime::arena::{UnifiedArena, DEFAULT_ARENA_ALIGN};
use bare_runtime::mem_guard::{HostMemInfo, MemoryGuard};
use bare_runtime::vmm_budget::{plan_vmm_startup, VmmBudgetPolicy, VmmBudgetTracker};
use std::sync::atomic::AtomicUsize;
use std::sync::Arc;

mod draft;
pub(super) mod gate;
pub(super) mod lanes;
#[path = "prefill.rs"]
mod prefill;
use draft::{Codrafter, Draft, TAPS};
use prefill::{PrefillOptions, RING_ROWS};

/// Rows of the DFlash-2 block, and of the widest EXACT decode tile.
const DRAFT_B: usize = 16;
/// Rows of the widest verification tile. Only verification needs multiple logits.
const VERIFY_B: usize = STEP_ROWS;
const PREFILL: usize = prefill::TILE_ROWS;
const _: () = assert!(RING_ROWS >= VERIFY_B);
const SCRATCH: [usize; 12] = [
    PREFILL * H,
    PREFILL * H,
    PREFILL * H,
    PREFILL * Q,
    PREFILL * KV,
    PREFILL * KV,
    PREFILL * Q,
    PREFILL * Q,
    PREFILL * I,
    PREFILL * I,
    PREFILL * I,
    VERIFY_B * V,
];

fn aligned(n: usize) -> usize {
    n.next_multiple_of(DEFAULT_ARENA_ALIGN)
}

fn matrix_bytes(n: usize, k: usize) -> usize {
    aligned(n * k / 2) + aligned(n * k / 16) + aligned(4)
}

// Wide tiles write and attend to RING_ROWS rows at a time. Leave enough space
// for the last of them not to evict a key the first one still needs, and for a
// full verification tile at the last position.
fn capacity(max_seq_len: usize, theta: f32) -> usize {
    let len = max_seq_len + VERIFY_B - 1;
    if theta == 0. {
        len
    } else {
        len.min(WINDOW + RING_ROWS - 1)
    }
}

impl MuseGlimmerConfig {
    /// Bytes for packed weights, BF16 KV rings and scratch in one device arena.
    pub fn arena_bytes(&self, max_seq_len: usize) -> Result<usize, String> {
        if max_seq_len == 0 || max_seq_len > self.max_position_embeddings.min(1 << 20) {
            return Err(format!("invalid Muse Glimmer context length {max_seq_len}"));
        }
        let matrix = matrix_bytes;
        let weights = 2 * matrix(V, H)
            + aligned(H * 2)
            + L * (4 * aligned(H * 2) + 3 * matrix(Q, H) + 2 * matrix(KV, H) + 3 * matrix(I, H));
        let scratch = SCRATCH.iter().map(|n| aligned(2 * n)).sum::<usize>()
            + aligned(4 * DRAFT_B * V)
            + aligned(std::mem::size_of::<Step>())
            + aligned(std::mem::size_of::<Ring>() * L);
        self.theta
            .iter()
            .try_fold(weights + scratch, |total, &theta| {
                total
                    .checked_add(2 * aligned(2 * KV * capacity(max_seq_len, theta)))
                    .ok_or_else(|| "Muse Glimmer arena overflow".into())
            })
    }
}

struct Matrix {
    w: u64,
    sc: u64,
    global: u64,
    g: f32,
    k: i32,
    n: i32,
    /// Rows per group of a striped matrix. Zero for the checkpoint's order.
    group: i32,
}
/// Adjacent rows of matrices with equal input width, launched as one projection.
fn segments(group: &[Matrix], out: &[u64]) -> Projection {
    let mut m = Segments {
        w: group[0].w,
        sc: group[0].sc,
        out: [0; 4],
        g: [0.; 4],
        end: [0; 4],
        split: i32::MAX,
        gap: 0,
    };
    let mut end = 0;
    for (i, (p, &out)) in group.iter().zip(out).enumerate() {
        let row = end as u64 * p.k as u64;
        assert!(p.w == m.w + row / 2 && p.sc == m.sc + row / 16 && p.group == group[0].group);
        end += p.n;
        (m.out[i], m.g[i], m.end[i]) = (out, p.g, end);
    }
    Projection::new(m, group[0].group)
}
enum Branch {
    Attn,
    Mlp,
}
struct Layer {
    norms: [u64; 4],
    pairs: Option<[u64; 2]>,
    /// Q, K, V and the attention gate are contiguous.
    proj: Vec<Matrix>,
    inputs: [f32; 3],
    /// Physical layouts of [gate/up, down], independent of execution mode.
    mlp_layout: [MlpLayout; 2],
    keys: u64,
    values: u64,
    capacity: u32,
    theta: f32,
}
/// The ring table read by `commit`.
fn ring_table(layers: &[Layer], global: KvFormat) -> Vec<u8> {
    layers
        .iter()
        .flat_map(|l| {
            let format = if l.theta == 0. {
                global
            } else {
                KvFormat::Bf16
            };
            let sizes = [l.capacity as i32, format as i32].map(i32::to_le_bytes);
            let mut ring = [l.keys, l.values].map(u64::to_le_bytes).concat();
            ring.extend(sizes.concat());
            ring
        })
        .collect()
}
struct Upload<'a> {
    st: &'a ShardedSafetensors,
    arena: UnifiedArena,
    tasks: Vec<CopyTask>,
}
impl Upload<'_> {
    fn alloc(&mut self, bytes: usize) -> Result<u64, String> {
        self.arena
            .alloc_aligned(bytes, DEFAULT_ARENA_ALIGN)
            .map(|s| s.device_ptr)
            .map_err(|e| e.to_string())
    }
    fn tensor(&mut self, name: &str) -> Result<u64, String> {
        let (file, v) = self.st.get(name)?;
        let len = v.byte_len();
        let off = self.st.archive(file).tensor_file_offset(&v);
        let dst = self.alloc(len)?;
        self.tasks.push(CopyTask {
            file,
            off,
            len,
            dst,
        });
        Ok(dst)
    }
    fn bf16(&mut self, name: &str, shape: &[usize]) -> Result<u64, String> {
        expect(self.st, name, DType::BF16, shape)?;
        self.tensor(name)
    }
    fn matrix(&mut self, names: &Nvfp4Names, input_scale: f32) -> Result<Matrix, String> {
        Ok(self
            .siblings(std::slice::from_ref(names), input_scale)?
            .remove(0))
    }
    /// Place all weights, then all block scales, so `segments` can span the group.
    fn siblings(&mut self, names: &[Nvfp4Names], input_scale: f32) -> Result<Vec<Matrix>, String> {
        let w = names.iter().map(|n| self.tensor(&n.weight));
        let w = w.collect::<Result<Vec<_>, _>>()?;
        let sc = names.iter().map(|n| self.tensor(&n.weight_scale));
        let sc = sc.collect::<Result<Vec<_>, _>>()?;
        let mut group = Vec::new();
        for ((names, w), sc) in names.iter().zip(w).zip(sc) {
            let g = scalar(self.st, &names.weight_scale_2)? * input_scale;
            group.push(Matrix {
                w,
                sc,
                global: upload_f32(&mut self.arena, &[g])?,
                g,
                k: names.in_features as i32,
                n: names.out_features as i32,
                group: 0,
            });
        }
        Ok(group)
    }
}

/// A verified tile whose rows are still in their physical slots.
struct Tile {
    step: Step,
    /// Rows whose inputs the caller has consumed, from the anchor down.
    path: Vec<usize>,
    /// The rows after the anchor were copied by `SuffixLookup`.
    lookup: bool,
    /// Rows proposed by the co-drafter, as a bit mask.
    grafts: u64,
    /// Rows of other lanes ahead of this tile in the shared head output.
    offset: usize,
}
impl Tile {
    /// Row of the head output that predicts what follows the consumed path.
    fn head_row(&self) -> usize {
        self.offset + self.path[self.path.len() - 1]
    }
    fn pred(&self) -> u32 {
        self.step.preds[self.path[self.path.len() - 1]] as u32
    }
    /// The rows with their origin, for `bare xray`.
    fn proposal(&self) -> Proposal {
        let rows = self.step.rows as usize;
        let ids: Vec<u32> = self.step.ids[..rows].iter().map(|&id| id as u32).collect();
        let copied = self.lookup || self.grafts & 1 == 1;
        Proposal::rows(&ids, Some(&self.step.parent[..rows]), |row| {
            if copied || self.grafts >> row & 1 == 1 {
                Source::Lookup
            } else {
                Source::Dflash2
            }
        })
    }
    /// Follow `token` if it was proposed after the consumed path.
    fn advance(&mut self, token: u32) -> bool {
        let last = self.path[self.path.len() - 1] as i32;
        let next = (1..self.step.rows as usize)
            .find(|&r| self.step.parent[r] == last && self.step.ids[r] as u32 == token);
        self.path.extend(next);
        next.is_some()
    }
}

/// Captured work. Tile contents live on the device, so every launch replays unchanged.
/// Indexed by the number of 16-row blocks; `verify[0]` is a single row.
#[derive(Default)]
struct Graphs {
    settle: [Option<CudaGraphExec>; WIDTHS],
    draft: [Option<CudaGraphExec>; WIDTHS],
    verify: [Option<CudaGraphExec>; WIDTHS],
}
const WIDTHS: usize = VERIFY_B / DRAFT_B + 1;

/// Rows of a full verification tile. `width` overrides the fastest average width on GB10 for
/// the KV format. Only adaptive FAST tiles are wider than the DFlash-2 block.
fn full_width(mode: ExecMode, adaptive: bool, nvfp4_kv: bool, width: Option<usize>) -> usize {
    match mode {
        ExecMode::Fast if adaptive => width.unwrap_or(if nvfp4_kv { 32 } else { 64 }),
        _ => DRAFT_B,
    }
}

/// `rows` rounded up to a width with its own graphs.
fn graph_width(rows: usize) -> usize {
    match rows {
        0..=1 => 1,
        _ => rows.next_multiple_of(DRAFT_B),
    }
}

/// What the CPU co-drafter contributed since the last reset.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CodrafterCounts {
    /// Rounds that verified a long repeat without running the assistant.
    pub copies: usize,
    /// Accepted tokens of those rounds.
    pub copied: usize,
    /// Rows added to the assistant's trees.
    pub grafted: usize,
    /// Accepted tokens from those rows.
    pub graft_accepted: usize,
}

pub struct MuseGlimmerEngine {
    graphs: Graphs,
    stream: CudaStream,
    mg: MuseGlimmerKernels,
    draft: Option<Draft>,
    // The public cursor advances only when the caller actually consumes an input,
    // even on a stop or cancellation. The next forward pass settles the path.
    tile: Option<Tile>,
    lookup: Option<SuffixLookup>,
    /// Replaces `lookup` in FAST mode.
    codrafter: Option<Codrafter>,
    workspace: Option<Arc<WorkspaceSuffixIndex>>,
    codrafted: CodrafterCounts,
    width: Option<usize>,
    proposed: usize,
    accepted: usize,
    draft_rounds: usize,
    tap: Tap,
    step: u64,
    rings: u64,
    embed: Matrix,
    head: Matrix,
    norm: u64,
    layers: Vec<Layer>,
    adapter_id: Option<[u8; 32]>,
    scratch: [u64; 12],
    device_logits: u64,
    logits: Vec<f32>,
    resident: Vec<u32>,
    max_seq_len: usize,
    prefill: PrefillOptions,
    visual: Vec<VisualRows>,
    _arena: UnifiedArena,
    ctx: CudaContext,
}

impl MuseGlimmerEngine {
    pub fn load(
        dir: &Path,
        ctx: CudaContext,
        guard: &MemoryGuard,
        max_seq_len: usize,
    ) -> Result<Self, String> {
        Self::load_inner(dir, ctx, guard, max_seq_len, None, None)
    }

    /// Zero steps grows an adaptive tree and copies long repeats from the context.
    /// `1..=15` selects a linear proposal.
    pub fn load_with_dflash2(
        dir: &Path,
        ctx: CudaContext,
        guard: &MemoryGuard,
        max_seq_len: usize,
        assistant: &Path,
        steps: usize,
    ) -> Result<Self, String> {
        Self::load_inner(dir, ctx, guard, max_seq_len, Some((assistant, steps)), None)
    }

    /// Bind one projection edit to the target for the lifetime of the engine.
    /// The optional DFlash-2 assistant uses the same steps as `load_with_dflash2`.
    pub fn load_with_adapter(
        dir: &Path,
        ctx: CudaContext,
        guard: &MemoryGuard,
        max_seq_len: usize,
        assistant: Option<(&Path, usize)>,
        adapter: &MuseAdapter,
    ) -> Result<Self, String> {
        Self::load_inner(dir, ctx, guard, max_seq_len, assistant, Some(adapter))
    }

    pub fn adapter_id(&self) -> Option<[u8; 32]> {
        self.adapter_id
    }

    /// Leaves every verified tile in `tap`.
    pub fn set_xray(&mut self, tap: Tap) {
        self.tap = tap;
    }

    pub fn dflash2_counts(&self) -> (usize, usize) {
        (self.proposed, self.accepted)
    }

    /// Verification rounds with at least one proposal since the last reset.
    pub fn dflash2_rounds(&self) -> usize {
        self.draft_rounds
    }

    fn load_inner(
        dir: &Path,
        ctx: CudaContext,
        guard: &MemoryGuard,
        max_seq_len: usize,
        assistant: Option<(&Path, usize)>,
        adapter: Option<&MuseAdapter>,
    ) -> Result<Self, String> {
        let cfg = MuseGlimmerConfig::from_dir(dir)?;
        let bytes = cfg
            .arena_bytes(max_seq_len)?
            .checked_add(adapter.map_or(0, MuseAdapter::arena_bytes))
            .ok_or("Muse Glimmer arena overflow")?;
        let draft_bytes = if assistant.is_some() {
            Draft::arena_bytes()
        } else {
            0
        };
        let total = bytes
            .checked_add(draft_bytes)
            .ok_or("Muse Glimmer arena overflow")?;
        ctx.set_current().map_err(|e| e.to_string())?;
        let device = CudaDevice::get(0).map_err(|e| e.to_string())?;
        let vmm_active =
            !vmm_disabled_by_env() && device.supports_vmm().map_err(|e| e.to_string())?;
        let cap = capacity(max_seq_len, 0.);
        let global_eager = prefill::global_kv_bytes(KvFormat::Bf16, cap);
        let fixed_resident_bytes = total
            .checked_sub(global_eager)
            .ok_or("Muse Glimmer arena overflow")?;
        if vmm_active {
            let info = HostMemInfo::read_proc_meminfo().map_err(|e| e.to_string())?;
            let granule = crate::kv_slab::DEFAULT_VMM_GRANULE_BYTES;
            let plane = KvFormat::Bf16.plane_bytes(cap);
            let reserved_plane =
                crate::kv_slab::align_up_granule(plane, granule).map_err(|e| e.to_string())?;
            let max_kv_virtual_bytes = (2 * (L / 4))
                .checked_mul(reserved_plane)
                .ok_or("Muse Glimmer VMM reservation overflow")?;
            plan_vmm_startup(
                guard,
                &info,
                fixed_resident_bytes as u64,
                0,
                max_kv_virtual_bytes as u64,
            )
            .map_err(|e| e.to_string())?;
        } else {
            guard
                .compute_budget(total as u64)
                .map_err(|e| e.to_string())?;
        }
        let budget = Arc::new(
            VmmBudgetTracker::new(VmmBudgetPolicy::from_guard_config(
                guard.config(),
                fixed_resident_bytes as u64,
            ))
            .map_err(|e| e.to_string())?,
        );
        let st = cfg.open_weights(dir)?;
        let binding = MuseGlimmerBinding::bind(&cfg, &st)?;
        let stream = CudaStream::new().map_err(|e| e.to_string())?;
        let mg = MuseGlimmerKernels::load().map_err(|e| e.to_string())?;
        let prefill = PrefillOptions::allocate(&device, cap, budget, Some(&stream))?;
        if vmm_active && prefill.global_kv.mode() != bare_cuda::vmm::VmmBackingMode::Vmm {
            return Err("Muse Glimmer VMM was requested but the global KV slabs fell back".into());
        }
        if prefill.global_kv.reserved_bytes() == 0 {
            return Err("Muse Glimmer global KV reservation is empty".into());
        }
        let bytes = bytes - prefill.global_kv_bytes();
        let mut upload = Upload {
            st: &st,
            arena: UnifiedArena::allocate_device(bytes, guard).map_err(|e| e.to_string())?,
            tasks: vec![],
        };
        let edit = adapter
            .map(|a| upload_bytes(&mut upload.arena, a.payload()))
            .transpose()?;
        let embed = upload.matrix(&binding.embed, 1.)?;
        let mut head = upload.matrix(&binding.head, 1.)?;
        let norm = upload.tensor(&binding.norm)?;
        let mut layers = Vec::with_capacity(L);
        for (index, (names, theta)) in binding.layers.iter().zip(cfg.theta).enumerate() {
            let mut norms = [0; 4];
            for (dst, name) in norms.iter_mut().zip(&names.norms) {
                *dst = upload.tensor(name)?;
            }
            let mut proj = upload.siblings(&names.projections[..4], 1.)?;
            proj.push(upload.matrix(&names.projections[4], 1.)?);
            for (p, input) in names.projections[5..].iter().zip(names.inputs) {
                proj.push(upload.matrix(p, input)?);
            }
            let cap = capacity(max_seq_len, theta);
            let (keys, values) = if theta == 0. {
                (0, 0)
            } else {
                let mut plane = || {
                    upload
                        .arena
                        .alloc_aligned(cap * KV * 2, DEFAULT_ARENA_ALIGN)
                        .map(|s| s.device_ptr)
                        .map_err(|e| e.to_string())
                };
                (plane()?, plane()?)
            };
            layers.push(Layer {
                norms,
                pairs: edit.map(|base| adapter::layer_pairs(base, index)),
                proj,
                inputs: names.inputs,
                mlp_layout: [MlpLayout::Canonical; 2],
                keys,
                values,
                capacity: cap as u32,
                theta,
            });
        }
        let global_ptrs = prefill.global_kv.plane_ptrs();
        let mut global_planes = global_ptrs.into_iter();
        for l in layers.iter_mut().filter(|l| l.theta == 0.) {
            let [keys, values] = global_planes
                .next()
                .ok_or("Muse Glimmer global KV is missing a plane")?;
            l.keys = keys;
            l.values = values;
        }
        if global_planes.next().is_some() {
            return Err("Muse Glimmer global KV has extra planes".into());
        }
        let mut scratch = [0; 12];
        for (p, n) in scratch.iter_mut().zip(SCRATCH) {
            *p = upload.alloc(n * 2)?;
        }
        let device_logits = upload.alloc(4 * DRAFT_B * V)?;
        let step = upload.alloc(std::mem::size_of::<Step>())?;
        let rings = upload_bytes(&mut upload.arena, &ring_table(&layers, KvFormat::Bf16))?;
        run_copy_tasks(&st, &upload.tasks)?;
        // The target matrices are resident and scratch is still unused.
        // A shared quantized input is required for the fused striped gate/up.
        let tmp = (scratch[10], 2 * SCRATCH[10]);
        let stripe = |group: &mut [Matrix]| -> Result<(), String> {
            let (first, n) = (&group[0], group.iter().map(|m| m.n as u32).sum());
            let weights = [first.w, first.sc];
            let rows = mg
                .stripe_projection(&stream, weights, first.k as u32, n, tmp.0, tmp.1)
                .map_err(|e| e.to_string())?;
            group.iter_mut().for_each(|m| m.group = rows);
            Ok(())
        };
        stripe(std::slice::from_mut(&mut head))?;
        for l in &mut layers {
            // Q, K, V and gate, then O.
            stripe(&mut l.proj[..4])?;
            stripe(&mut l.proj[4..5])?;
            if l.inputs[0] != l.inputs[1] {
                continue;
            }
            let matrices = [5, 6, 7].map(|index| Self::fast(&l.proj[index], 0));
            l.mlp_layout = mg
                .prepare_mlp(&stream, matrices, H as u32, I as u32, tmp.0, tmp.1)
                .map_err(|e| e.to_string())?;
        }
        stream.synchronize().map_err(|e| e.to_string())?;
        let mut draft = assistant
            .map(|(path, steps)| {
                crate::startup::step(crate::startup::Step::Dflash);
                Draft::load(path, steps, guard)
            })
            .transpose()?;
        if let Some(draft) = draft.as_mut() {
            draft.stripe(&mg, &stream, tmp.0, tmp.1)?;
            stream.synchronize().map_err(|e| e.to_string())?;
        }
        let adaptive = draft.as_ref().is_some_and(|d| d.steps == 0);
        let mut engine = Self {
            graphs: Graphs::default(),
            stream,
            mg,
            draft,
            tile: None,
            lookup: None,
            codrafter: None,
            workspace: None,
            codrafted: CodrafterCounts::default(),
            width: None,
            proposed: 0,
            accepted: 0,
            draft_rounds: 0,
            tap: Tap::default(),
            step,
            rings,
            embed,
            head,
            norm,
            layers,
            adapter_id: adapter.map(MuseAdapter::id),
            scratch,
            device_logits,
            logits: vec![0.; V],
            resident: Vec::new(),
            max_seq_len,
            prefill,
            visual: Vec::new(),
            _arena: upload.arena,
            ctx,
        };
        engine.configure_lookup(adaptive);
        Ok(engine)
    }

    /// Restrict draft proposals to `rows` vocabulary entries: every control token, then the
    /// byte pieces and earliest BPE merges of `tokenizer` (a `tokenizer.json`). `None`, the
    /// default, uses the full head. Verification always scores all rows, so outputs do not change.
    pub fn configure_shortlist(
        &mut self,
        tokenizer: &Path,
        rows: Option<usize>,
    ) -> Result<(), String> {
        let Some(draft) = &mut self.draft else {
            return Err("Muse Glimmer draft shortlists require a DFlash-2 assistant".into());
        };
        draft.columns = match rows {
            Some(rows) => shortlist_rows(&read_json(tokenizer)?, rows)?,
            None => V,
        };
        self.graphs.draft = Default::default();
        Ok(())
    }

    /// Propose verbatim repeats of the context in place of drafting. On by default with the
    /// adaptive DFlash-2 tree, and usable without an assistant.
    pub fn configure_lookup(&mut self, enabled: bool) {
        self.lookup =
            enabled.then(|| SuffixLookup::new(&self.resident).with_max_verify_width(DRAFT_B));
    }

    /// Rows per FAST verification tile: 16, 32, 48 or 64. `None` follows the KV format: 64
    /// with BF16, 32 with NVFP4.
    /// EXACT and linear proposals always verify 16 rows. The output is the same at any width.
    pub fn set_verify_width(&mut self, width: Option<usize>) -> Result<(), String> {
        if width.is_some_and(|w| !matches!(w, 16 | 32 | 48 | 64)) {
            return Err("Muse Glimmer verify width must be 16, 32, 48 or 64".into());
        }
        self.width = width;
        Ok(())
    }

    /// Rows of a full verification tile in the current mode.
    pub fn verify_width(&self) -> usize {
        let adaptive = self.draft.as_ref().is_none_or(|d| d.steps == 0);
        full_width(self.prefill.mode, adaptive, self.nvfp4_kv(), self.width)
    }

    /// Draft from the conversation, its dropped turns and the workspace index on the CPU, next
    /// to the assistant: long repeats replace its draft, other matches join its tree. FAST
    /// only, in place of `configure_lookup`. `calib` also learns token successors from the
    /// session. Off by default: it is no faster on average.
    pub fn configure_codrafter(&mut self, enabled: bool, calib: bool) {
        self.codrafter =
            enabled.then(|| Codrafter::new(&self.resident, self.workspace.clone(), calib));
    }

    /// Files that the co-drafter may quote.
    pub fn set_workspace_index(&mut self, index: Option<Arc<WorkspaceSuffixIndex>>) {
        if let Some(c) = &mut self.codrafter {
            c.set_workspace(index.clone());
        }
        self.workspace = index;
    }

    pub fn codrafter_counts(&self) -> CodrafterCounts {
        self.codrafted
    }

    /// BF16 projection of sibling matrices into `[rows, n]` outputs, at most one verification
    /// tile per launch.
    fn fuse(&self, m: Projection, k: i32, x: u64, rows: u32) -> Result<(), CudaError> {
        self.fuse_as(self.prefill.mode, m, k, x, rows)
    }

    fn fuse_as(
        &self,
        mode: ExecMode,
        mut m: Projection,
        k: i32,
        x: u64,
        rows: u32,
    ) -> Result<(), CudaError> {
        let step = match mode {
            ExecMode::Exact => DRAFT_B,
            ExecMode::Fast => VERIFY_B,
        } as u32;
        let mut first = 0;
        while first < rows {
            let count = (rows - first).min(step);
            let x = x + u64::from(first) * k as u64 * 2;
            match mode {
                ExecMode::Exact => self.mg.fused(&self.stream, x, m, k, count)?,
                ExecMode::Fast => self.mg.wide_step_fused(&self.stream, x, m, k, count)?,
            }
            let (mut start, ends) = (0, m.end);
            for (out, end) in m.out.iter_mut().zip(ends) {
                *out += u64::from(count) * (end - start).max(0) as u64 * 2;
                start = end;
            }
            first += count;
        }
        Ok(())
    }

    fn linear(&self, m: &Matrix, x: u64, y: u64, rows: u32) -> Result<(), CudaError> {
        let tile = self.prefill.mode == ExecMode::Fast && rows as usize <= VERIFY_B;
        if prefill::is_wide(rows) && !tile {
            return self.wide_linear(m, x, y, rows);
        }
        self.fuse(segments(std::slice::from_ref(m), &[y]), m.k, x, rows)
    }

    fn packed_linear(&self, m: &Matrix, x: u64, y: u64, rows: u32) -> Result<(), CudaError> {
        self.mg.projection(
            &self.stream,
            x,
            m.w,
            m.sc,
            m.global,
            m.k,
            m.n,
            y,
            rows,
            true,
        )
    }

    /// Both target branches project into scratch[2]. Select the post norm
    /// and its optional edit together, including during graph capture.
    fn residual_norm(
        &self,
        l: &Layer,
        branch: Branch,
        x: u64,
        out: NormOut,
        rows: u32,
    ) -> Result<(), CudaError> {
        self.residual_norm_from(l, branch, self.scratch[2], x, out, rows)
    }

    fn residual_norm_from(
        &self,
        l: &Layer,
        branch: Branch,
        tmp: u64,
        x: u64,
        out: NormOut,
        rows: u32,
    ) -> Result<(), CudaError> {
        let (post, index) = match branch {
            Branch::Attn => (l.norms[1], 0),
            Branch::Mlp => (l.norms[3], 1),
        };
        match l.pairs {
            Some(pairs) => {
                self.mg
                    .edited_residual_norm(&self.stream, tmp, post, x, out, rows, pairs[index])
            }
            None => self.mg.residual_norm(&self.stream, tmp, post, x, out, rows),
        }
    }

    /// Only canonical EXACT folds integer packing into the pre-MLP norm.
    fn mlp_input(&self, l: &Layer) -> NormOut {
        let [_, norm, .., up, quant, _] = self.scratch;
        let mut out = NormOut {
            w: l.norms[2],
            centered: 1.,
            ..Default::default()
        };
        if self.prefill.mode == ExecMode::Fast || l.mlp_layout[0] != MlpLayout::Canonical {
            out.out = norm;
        } else {
            let [a, b] = packed_inputs(l, quant, up);
            out.packed = [a.0, if b.0 == a.0 { 0 } else { b.0 }];
            out.global = [a.1, b.1];
        }
        out
    }

    /// MLP of one decode tile of `mlp_input` into `scratch[2]`.
    fn mlp(&self, l: &Layer, rows: u32) -> Result<(), CudaError> {
        let (s, mg) = (&self.stream, &self.mg);
        let [_, norm, tmp, .., ff, up, quant, _] = self.scratch;
        if self.prefill.mode == ExecMode::Fast || l.mlp_layout[0] != MlpLayout::Canonical {
            return self.nvfp4_mlp(l, [norm, quant, ff, up, tmp], rows);
        }
        let [gate, up_proj, down] = &l.proj[5..] else {
            unreachable!()
        };
        mg.gate_up(
            s,
            GateUp {
                x: packed_inputs(l, quant, up).map(|(x, _)| x),
                w: [gate.w, up_proj.w],
                sc: [gate.sc, up_proj.sc],
                g: [gate.g, up_proj.g],
                k: H as i32,
                n: I as i32,
                out: ff,
            },
            rows,
        )?;
        mg.pack_int(s, ff, quant, I as u32, rows, l.inputs[2])?;
        self.packed_linear(down, quant, tmp, rows)
    }

    /// Run `rows` tokens of the device tile, leaving the final norm of every row in
    /// `scratch[1]`. `pos` is only known, and only needed, when image rows replace some
    /// embeddings.
    fn forward(&self, pos: Option<usize>, rows: u32) -> Result<(), CudaError> {
        let s = &self.stream;
        let mg = &self.mg;
        let [x, norm, tmp, q, k, v, gate, attn, ..] = self.scratch;
        let pre = |w: u64, centered: f32, tap: u64| NormOut {
            w,
            out: norm,
            tap,
            centered,
            ..Default::default()
        };
        let first = self.layers[0].norms[0];
        mg.embed_norm(
            s,
            self.step + Step::IDS,
            [0; 32],
            self.embed.w,
            self.embed.sc,
            self.embed.g,
            x,
            pre(first, 1., 0),
            rows,
        )?;
        if let Some(pos) = pos {
            if self.splice(pos, rows as usize)? {
                mg.norm(s, x, first, norm, H as u32, rows, 1e-5, true, false)?;
            }
        }
        for (index, l) in self.layers.iter().enumerate() {
            self.fuse(
                segments(&l.proj[..4], &[q, k, v, gate]),
                H as i32,
                norm,
                rows,
            )?;
            self.attend(l, [q, k, v, gate, attn], None, rows)?;
            self.linear(&l.proj[4], attn, tmp, rows)?;
            self.residual_norm(l, Branch::Attn, x, self.mlp_input(l), rows)?;
            self.mlp(l, rows)?;
            let tap = self.draft.as_ref().and_then(|d| {
                let tap = TAPS.iter().position(|&i| i == index)?;
                Some(d.taps + (tap * H * 2) as u64)
            });
            // The last layer flows into the uncentered output norm.
            let (next, centered) = match self.layers.get(index + 1) {
                Some(l) => (l.norms[0], 1.),
                None => (self.norm, 0.),
            };
            self.residual_norm(
                l,
                Branch::Mlp,
                x,
                pre(next, centered, tap.unwrap_or(0)),
                rows,
            )?;
        }
        Ok(())
    }

    /// Raw head outputs for `rows` rows from `first`.
    fn output(&self, first: usize, rows: u32) -> Result<(), CudaError> {
        let [_, norm, .., head] = self.scratch;
        self.linear(&self.head, norm + (first * H * 2) as u64, head, rows)
    }

    fn read_logits(&mut self, row: usize) -> Result<(), CudaError> {
        self.read_logits_at(self.scratch[11] + (row * V * 2) as u64)
    }

    /// Copy one row of raw head outputs at `head` to `logits`.
    fn read_logits_at(&mut self, head: u64) -> Result<(), CudaError> {
        self.mg
            .logits(&self.stream, head, self.device_logits, V as u32)?;
        // SAFETY: the initialized f32 storage is writable for exactly V * 4 bytes.
        let bytes =
            unsafe { std::slice::from_raw_parts_mut(self.logits.as_mut_ptr().cast(), V * 4) };
        bare_cuda::copy_from_device_on_stream(bytes, self.device_logits, &self.stream)
    }

    /// Move the consumed path of the last tile onto consecutive slots and feed its target
    /// features to the assistant. Rows past the path only touch slots that the next tile
    /// rewrites before any query can reach them. `rows` covers the path.
    fn settle(&self, rows: usize) -> Result<(), CudaError> {
        let taps = self.draft.as_ref().map_or(0, |d| d.taps);
        self.mg
            .commit(&self.stream, self.step, self.rings, L as i32, taps)?;
        match &self.draft {
            Some(d) => d.context(self, None, rows),
            None => Ok(()),
        }
    }

    /// Teach the co-drafter what followed the last tile, before it proposes the next one.
    fn learn(&mut self) {
        if let (Some(c), Some(tile)) = (&mut self.codrafter, &self.tile) {
            c.observe(tile, &self.resident);
        }
    }

    /// Start a tile at the cursor and hand the previous path to `settle`. Returns the rows to
    /// settle, or zero.
    fn begin(&mut self, pos: usize, ids: &[u32]) -> Result<usize, CudaError> {
        let mut begin = Begin {
            pos: pos as i32,
            rows: ids.len() as i32,
            ..Default::default()
        };
        for (dst, &id) in begin.ids.iter_mut().zip(ids) {
            *dst = text_id(id);
        }
        let tile = self.tile.take();
        if let Some(tile) = &tile {
            begin.base = tile.step.pos;
            begin.keep = tile.path.len() as i32;
            for (dst, &row) in begin.path.iter_mut().zip(&tile.path) {
                *dst = row as i32;
            }
            if let (true, Some(lookup)) = (tile.lookup, &mut self.lookup) {
                lookup.observe(tile.path.len() - 1, tile.step.rows as usize - 1);
            }
        }
        self.mg.begin(&self.stream, self.step, begin)?;
        Ok(tile.map_or(0, |t| t.path.len().next_multiple_of(DRAFT_B)))
    }

    fn run(&mut self, tokens: &[u32], logits: bool) -> Result<(), CudaError> {
        self.ctx.set_current()?;
        self.ensure_global_kv_committed(self.resident.len() + tokens.len())
            .map_err(Self::vmm_commit_error)?;
        self.learn();
        let mut offset = 0;
        while offset < tokens.len() {
            let pos = self.pos() + offset;
            let width = prefill::tile_rows(self.prefill.mode, tokens.len() - offset);
            let ids = &tokens[offset..offset + width];
            let wide = prefill::is_wide(width as u32);
            let settle = self.begin(pos, if wide { &[] } else { ids })?;
            if settle > 0 {
                self.settle(settle)?;
            }
            let last = logits && offset + width == tokens.len();
            if wide {
                self.forward_wide(ids, pos as u32, last)?;
            } else {
                self.forward(Some(pos), width as u32)?;
            }
            if let Some(d) = &self.draft {
                d.context(self, Some(pos), width)?;
            }
            offset += width;
            if last {
                self.output(width - 1, 1)?;
            }
        }
        if logits {
            self.read_logits(0)?;
        }
        Ok(())
    }

    /// Settle the last verified tile now rather than in the next forward pass, so that the
    /// KV planes hold exactly `resident()`.
    pub fn flush_pending_settle(&mut self) -> Result<(), String> {
        if self.tile.is_none() {
            return Ok(());
        }
        self.ctx.set_current().map_err(|e| e.to_string())?;
        self.learn();
        let pos = self.pos();
        let result = self.begin(pos, &[]).and_then(|rows| self.settle(rows));
        if let Err(e) = result {
            self.reset_caches()?;
            return Err(e.to_string());
        }
        Ok(())
    }

    /// Whether `tokens` can follow the resident ones.
    fn check_prompt(&self, tokens: &[u32]) -> Result<(), String> {
        let start = self.pos();
        if tokens.is_empty() || tokens.len() > self.max_seq_len - start {
            return Err(format!(
                "expected 1..={} Muse Glimmer input tokens",
                self.max_seq_len - start
            ));
        }
        let invalid = |&(i, &id): &(usize, &u32)| id as usize >= V && !self.is_visual(start + i);
        if let Some((_, id)) = tokens.iter().enumerate().find(invalid) {
            return Err(format!("invalid Muse Glimmer token {id}"));
        }
        Ok(())
    }

    fn append(&mut self, tokens: &[u32], logits: bool) -> Result<(), String> {
        self.check_prompt(tokens)?;
        if let Err(e) = self.run(tokens, logits) {
            // A failed launch may have overwritten local ring entries.
            self.reset_caches()?;
            return Err(e.to_string());
        }
        self.hold_prompt(tokens);
        Ok(())
    }

    /// Record prompt tokens that the KV planes now hold.
    fn hold_prompt(&mut self, tokens: &[u32]) {
        self.resident.extend_from_slice(tokens);
        if let Some(lookup) = &mut self.lookup {
            lookup.push_tokens(tokens);
        }
        if let Some(c) = &mut self.codrafter {
            c.push_prompt(tokens);
        }
    }

    /// Consume `token` and return the target's next token. `cap` bounds useful proposals.
    fn advance(&mut self, token: u32, cap: usize) -> Result<u32, String> {
        match self.follow(token) {
            Some(pred) => Ok(pred),
            None => self.verify(token, cap).map_err(|e| e.to_string()),
        }
    }

    /// Consume `token`. Returns the next token if the last tile already verified it.
    fn follow(&mut self, token: u32) -> Option<u32> {
        self.resident.push(token);
        if let Some(lookup) = &mut self.lookup {
            lookup.push_tokens(&[token]);
        }
        if let Some(c) = &mut self.codrafter {
            c.push(token);
        }
        if let Some(tile) = &mut self.tile {
            if tile.advance(token) {
                self.accepted += 1;
                let row = tile.path[tile.path.len() - 1];
                self.codrafted.copied += usize::from(tile.grafts & 1 == 1);
                self.codrafted.graft_accepted += usize::from(tile.grafts >> row & 1 == 1);
                return Some(tile.pred());
            }
        }
        None
    }

    /// Verify a tile starting with the last resident token.
    fn verify(&mut self, token: u32, cap: usize) -> Result<u32, CudaError> {
        self.ctx.set_current()?;
        let (ids, draft, lookup) = self.plan(token, cap, self.verify_width());
        self.verify_tile(&ids, draft, lookup)
    }

    /// Host proposals for a tile of up to `width` rows that starts with `token`, the last
    /// resident token. Returns its chain, whether to draft, and whether the chain is a copy
    /// found by `lookup`.
    fn plan(&mut self, token: u32, cap: usize, width: usize) -> (Vec<u32>, bool, bool) {
        self.learn();
        let limit = width.min(cap) - 1;
        let fast = self.prefill.mode == ExecMode::Fast;
        if let Some(c) = self.codrafter.as_mut().filter(|_| fast) {
            let mut ids = vec![token];
            ids.extend(c.propose(&self.resident, limit).unwrap_or_default());
            let draft = cap > 1 && ids.len() == 1;
            return (ids, draft, false);
        }
        let copy = self.lookup.as_ref().and_then(|l| {
            let copy = l.propose_skip_drafter(limit)?;
            // Image rows have no token to propose.
            let text = copy.iter().take_while(|&&id| (id as usize) < V);
            Some(text.copied().collect::<Vec<_>>()).filter(|ids| !ids.is_empty())
        });
        let lookup = copy.is_some();
        let mut ids = vec![token];
        ids.extend(copy.unwrap_or_default());
        (ids, cap > 1 && !lookup, lookup)
    }

    fn verify_tile(&mut self, ids: &[u32], draft: bool, lookup: bool) -> Result<u32, CudaError> {
        let draft = draft && self.draft.is_some();
        let rows = if draft {
            self.verify_width()
        } else {
            graph_width(ids.len())
        };
        let needed = self.resident.len().saturating_sub(1).saturating_add(rows);
        self.ensure_global_kv_committed(needed)
            .map_err(Self::vmm_commit_error)?;
        let settle = self.begin(self.resident.len() - 1, ids)?;
        self.score(settle, draft, rows, lookup)
    }

    /// Verify `rows` rows of the device tile, after settling the previous one and drafting if
    /// requested.
    fn score(
        &mut self,
        settle: usize,
        draft: bool,
        rows: usize,
        lookup: bool,
    ) -> Result<u32, CudaError> {
        // Capture on first use. Nothing in a graph depends on host state but its width.
        let mut graphs = std::mem::take(&mut self.graphs);
        let stream = &self.stream;
        let replay = |graph: &mut Option<CudaGraphExec>,
                      work: &dyn Fn() -> Result<(), CudaError>| {
            if graph.is_none() {
                *graph = Some(CudaGraphExec::capture(stream, work)?);
            }
            graph.as_ref().unwrap().launch(stream)
        };
        let mut grafts = 0;
        let result = (|| {
            if settle > 0 {
                replay(&mut graphs.settle[settle / DRAFT_B], &|| {
                    self.settle(settle)
                })?;
            }
            if draft {
                replay(&mut graphs.draft[rows / DRAFT_B], &|| {
                    self.draft.as_ref().unwrap().propose(self, rows)
                })?;
                grafts = self.graft(rows)?;
            }
            replay(&mut graphs.verify[rows / DRAFT_B], &|| {
                let rows = rows as u32;
                self.forward(None, rows)?;
                self.output(0, rows)?;
                self.mg.winners(
                    stream,
                    self.scratch[11],
                    self.step + Step::PREDS,
                    V as u32,
                    rows,
                )
            })?;
            Step::read(self.step, stream)
        })();
        self.graphs = graphs;
        let step = result?;
        Ok(self.hold(step, draft, lookup, grafts, 0))
    }

    /// Let the co-drafter change the drafted device tile. Returns a mask of the added rows.
    fn graft(&self, rows: usize) -> Result<u64, CudaError> {
        let fast = self.prefill.mode == ExecMode::Fast;
        if let Some(c) = self.codrafter.as_ref().filter(|c| fast && c.grafts()) {
            let tree = Step::read(self.step, &self.stream)?;
            if let Some((tree, added)) = c.graft(&tree, rows, &self.resident) {
                tree.write(self.step)?;
                return Ok(added);
            }
        }
        Ok(0)
    }

    /// Keep a verified tile, whose head rows start at `offset`, and return its first
    /// prediction.
    fn hold(
        &mut self,
        step: Step,
        draft: bool,
        lookup: bool,
        mut grafts: u64,
        offset: usize,
    ) -> u32 {
        self.proposed += step.rows as usize - 1;
        self.draft_rounds += usize::from(step.rows > 1);
        let copied = !draft && !lookup && step.rows > 1;
        self.codrafted.copies += usize::from(copied);
        self.codrafted.grafted += grafts.count_ones() as usize;
        // The anchor's bit marks a copy.
        grafts |= u64::from(copied);
        let tile = Tile {
            step,
            path: vec![0],
            lookup,
            grafts,
            offset,
        };
        let pred = tile.pred();
        self.tap.publish(|| tile.proposal());
        self.tile = Some(tile);
        pred
    }
}

/// Packed gate and up inputs. A second copy exists only when their input scales differ.
fn packed_inputs(l: &Layer, quant: u64, up: u64) -> [(u64, f32); 2] {
    let [gate, up_scale, _] = l.inputs;
    let second = if gate == up_scale { quant } else { up };
    [(quant, gate), (second, up_scale)]
}

/// The embedded token: image rows embed token zero before their features replace it.
fn text_id(id: u32) -> i32 {
    if id as usize >= V || id == vision::IMAGE_TOKEN_ID {
        0
    } else {
        id as i32
    }
}

/// Projected image features, `[rows, 6656]` BF16, for the prompt rows from `pos`.
pub struct VisualRows {
    pub pos: usize,
    pub rows: usize,
    pub features: Arc<DeviceBuffer>,
}

impl MuseGlimmerEngine {
    /// Image features for prompt rows that have yet to run. Their IDs may be any value, so a
    /// caller can make them identify the image to prefix caches. Replaces earlier rows.
    pub fn set_visual_rows(&mut self, rows: Vec<VisualRows>) -> Result<(), String> {
        for r in &rows {
            if r.features.len_bytes() < r.rows * H * 2 {
                return Err("Muse Glimmer image features are too short".into());
            }
        }
        // Queued prefill work may still read the old features.
        self.stream.synchronize().map_err(|e| e.to_string())?;
        self.visual = rows;
        Ok(())
    }

    fn is_visual(&self, pos: usize) -> bool {
        let covers = |r: &VisualRows| (r.pos..r.pos + r.rows).contains(&pos);
        self.visual.iter().any(covers)
    }

    /// Overwrite the hidden states of image rows among `rows` from `pos`.
    fn splice(&self, pos: usize, rows: usize) -> Result<bool, CudaError> {
        self.splice_at(self.scratch[0], pos, rows)
    }

    /// `splice` for hidden states at `x`.
    fn splice_at(&self, x: u64, pos: usize, rows: usize) -> Result<bool, CudaError> {
        let mut any = false;
        for r in &self.visual {
            let (first, end) = (pos.max(r.pos), (pos + rows).min(r.pos + r.rows));
            if first >= end {
                continue;
            }
            any = true;
            bare_cuda::copy_device_async(
                x + ((first - pos) * H * 2) as u64,
                r.features.as_device_ptr() + ((first - r.pos) * H * 2) as u64,
                (end - first) * H * 2,
                &self.stream,
            )?;
        }
        Ok(any)
    }
}

/// The opt-in 128K shortlist, and the default before the full head replaced it. Engines load
/// with every row; pass this to [`MuseGlimmerEngine::configure_shortlist`] to restrict them.
pub const DEFAULT_SHORTLIST: usize = 131_072;
const CONTROL: usize = 200_000;

/// Validate that token IDs follow merge order, as `rows` keeps a prefix of them, and return
/// the number of head columns including every control token.
fn shortlist_rows(tokenizer: &Value, rows: usize) -> Result<usize, String> {
    if !(V - CONTROL + 256..=V).contains(&rows) || !rows.is_multiple_of(8) {
        return Err(format!(
            "Muse Glimmer shortlist must be a multiple of 8 in {}..={V}",
            V - CONTROL + 256
        ));
    }
    let model = &tokenizer["model"];
    let vocab = model["vocab"].as_object().ok_or("missing model.vocab")?;
    let merges = model["merges"].as_array().ok_or("missing model.merges")?;
    if model["type"] != "BPE" || vocab.len() != CONTROL {
        return Err("expected the Muse Glimmer BPE tokenizer".into());
    }
    let bytes = vocab
        .iter()
        .filter(|(piece, id)| piece.chars().count() == 1 && id.as_u64().is_some_and(|id| id < 256));
    let mut last = 255;
    for merge in merges {
        let piece = match merge {
            Value::Array(pair) => pair.iter().filter_map(Value::as_str).collect(),
            Value::String(pair) => pair.replacen(' ', "", 1),
            _ => String::new(),
        };
        let id = vocab.get(&piece).and_then(Value::as_u64);
        // Several merges can spell one piece.
        match id {
            Some(id) if id == last || id == last + 1 => last = id,
            _ => return Err("Muse Glimmer token IDs do not follow BPE merge order".into()),
        }
    }
    if bytes.count() != 256 || last as usize != CONTROL - 1 {
        return Err("Muse Glimmer tokenizer lacks byte pieces or merges".into());
    }
    Ok(rows)
}

impl BareModelEngine for MuseGlimmerEngine {
    fn model_type(&self) -> &'static str {
        "muse_glimmer"
    }
    fn eos_token_id(&self) -> u32 {
        200001
    }
    fn is_stop_token(&self, t: u32) -> bool {
        matches!(t, 200001 | 200008)
    }
    fn vocab_size(&self) -> usize {
        V
    }
    fn max_seq_len(&self) -> usize {
        self.max_seq_len
    }
    fn pos(&self) -> usize {
        self.resident.len()
    }
    fn reset_caches(&mut self) -> Result<(), String> {
        self.resident.clear();
        self.tile = None;
        if self.lookup.is_some() {
            self.configure_lookup(true);
        }
        if let Some(c) = &mut self.codrafter {
            c.rebase(&[], &[]);
        }
        self.codrafted = CodrafterCounts::default();
        self.proposed = 0;
        self.accepted = 0;
        self.draft_rounds = 0;
        if vmm_shrink_enabled_by_env() {
            self.ctx.set_current().map_err(|e| e.to_string())?;
            self.prefill.global_kv.shrink_on_reset(&self.stream)?;
        }
        Ok(())
    }
    fn prefix_reuse_len(&self, prompt: &[u32]) -> usize {
        compute_prefix_reuse_len(&self.resident, false, self.pos(), prompt, false)
    }
    fn prefill(&mut self, tokens: &[u32]) -> Result<u32, String> {
        self.append(tokens, true)?;
        Ok(argmax_f32(&self.logits) as u32)
    }
    /// Speculative with an assistant. Whatever the caller picks from `logits`, the next call
    /// either follows a verified proposal or starts a new tile, so a seeded sampler draws
    /// exactly the tokens it would draw from the target alone.
    fn decode_step(&mut self, token: u32) -> Result<u32, String> {
        let cap = self.max_seq_len - self.pos();
        if cap == 0 || token as usize >= V {
            return Err("invalid Muse Glimmer token or exhausted capacity".into());
        }
        self.ensure_global_kv_committed(self.pos() + 1)?;
        let result = self.advance(token, cap).and_then(|pred| {
            let row = self.tile.as_ref().map_or(0, Tile::head_row);
            self.read_logits(row).map_err(|e| e.to_string())?;
            Ok(pred)
        });
        if result.is_err() {
            self.reset_caches()?;
        }
        result
    }
    fn greedy_step(&mut self, token: u32, remaining: usize) -> Result<u32, String> {
        let cap = remaining.min(self.max_seq_len - self.pos());
        if cap == 0 || token as usize >= V {
            return Err("invalid Muse Glimmer greedy token or exhausted capacity".into());
        }
        self.ensure_global_kv_committed(self.pos() + 1)?;
        let result = self.advance(token, cap);
        if result.is_err() {
            self.reset_caches()?;
        }
        result
    }
    fn logits(&self) -> &[f32] {
        &self.logits
    }
    fn logits_mut(&mut self) -> Option<&mut [f32]> {
        Some(&mut self.logits)
    }
    fn sync_logits(&mut self) -> Result<(), String> {
        let row = self.tile.as_ref().map(Tile::head_row);
        // Without a tile the last call was a prefill, which reads its logits.
        row.map_or(Ok(()), |row| {
            self.read_logits(row).map_err(|e| e.to_string())
        })
    }
}

/// DFlash-2 KV rings and their geometry for prefix snapshots.
pub struct DraftLayout {
    pub rings: Vec<(u64, u64)>,
    pub rows: usize,
    pub row_bytes: usize,
}

/// One target layer's KV planes for prefix snapshots.
#[derive(Clone, Copy, Debug)]
pub struct KvLayout {
    pub keys: u64,
    pub values: u64,
    /// Ring capacity in tokens.
    pub rows: usize,
    /// Append-only, so a row stays valid when later rows are dropped.
    pub global: bool,
    format: KvFormat,
}
impl KvLayout {
    /// Bytes per token of one plane.
    pub fn row_bytes(&self) -> usize {
        self.format.plane_bytes(1)
    }
    pub fn plane_bytes(&self) -> usize {
        self.format.plane_bytes(self.rows)
    }
    /// `(offset, bytes)` pieces of a plane that hold slots `0..rows`.
    pub fn parts(&self, rows: usize) -> Vec<(usize, usize)> {
        self.parts_range(0, rows)
    }
    /// `(offset, bytes)` pieces of a plane that hold slots `start_slot..start_slot + rows`,
    /// cut off at the plane's capacity.
    pub fn parts_range(&self, start_slot: usize, rows: usize) -> Vec<(usize, usize)> {
        let start = start_slot.min(self.rows);
        let rows = rows.min(self.rows - start);
        let pieces = self.format.slot_parts(start, self.rows).into_iter();
        pieces
            .map(|(offset, n)| (offset, n * rows))
            .filter(|&(_, n)| n > 0)
            .collect()
    }
    pub fn is_nvfp4(&self) -> bool {
        self.format == KvFormat::Nvfp4
    }
    /// The `.bssd` v2 name of this plane's format.
    pub fn kv_format_wire(&self) -> crate::prefix_cache::ssd_cache::format::KvFormat {
        use crate::prefix_cache::ssd_cache::format::KvFormat as Wire;
        match self.format {
            KvFormat::Bf16 => Wire::Bf16,
            KvFormat::Nvfp4 => Wire::Nvfp4,
        }
    }
    #[cfg(test)]
    pub(super) fn for_test(keys: u64, values: u64, rows: usize, global: bool, nvfp4: bool) -> Self {
        let format = if nvfp4 {
            KvFormat::Nvfp4
        } else {
            KvFormat::Bf16
        };
        Self {
            keys,
            values,
            rows,
            global,
            format,
        }
    }
}

impl MuseGlimmerEngine {
    /// Demand-paged global KV counters for this engine's live slabs.
    pub fn vmm_stats(&self) -> VmmSlabStats {
        self.prefill.global_kv.stats()
    }
    /// Denied VMM commits for this engine's global KV budget.
    pub fn vmm_denied_total(&self) -> u64 {
        crate::kv_slab::vmm_denied_count(Some(self.prefill.global_kv.budget().as_ref()))
    }
    pub fn ctx(&self) -> &CudaContext {
        &self.ctx
    }
    pub fn stream(&self) -> &CudaStream {
        &self.stream
    }
    pub fn resident(&self) -> &[u32] {
        &self.resident
    }
    /// Declare that the KV planes now hold `tokens`. Call `flush_pending_settle` before
    /// replacing or shortening them.
    pub fn set_resident(&mut self, tokens: Vec<u32>) {
        self.tile = None;
        if let Some(c) = &mut self.codrafter {
            c.rebase(&self.resident, &tokens);
        }
        self.resident = tokens;
        if self.lookup.is_some() {
            self.configure_lookup(true);
        }
    }
    pub fn device_logits_ptr(&self) -> u64 {
        self.device_logits
    }
    pub fn kv_layout(&self) -> Vec<KvLayout> {
        self.layers
            .iter()
            .map(|l| KvLayout {
                keys: l.keys,
                values: l.values,
                rows: l.capacity as usize,
                global: l.theta == 0.,
                format: self.kv_format(l),
            })
            .collect()
    }
    pub fn draft_layout(&self) -> Option<DraftLayout> {
        self.draft.as_ref().map(|d| DraftLayout {
            rings: d.kv_rings().collect(),
            rows: Draft::ring_rows(),
            row_bytes: Draft::row_bytes(),
        })
    }
    /// First position that local rings written up to `pos` can be cut back to: later tokens
    /// have overwritten part of the window of earlier ones. The last tile may have written
    /// `VERIFY_B` rows from its start.
    pub fn first_rewind(&self, pos: usize) -> usize {
        let local = capacity(self.max_seq_len, 1.);
        match (pos + VERIFY_B).saturating_sub(local) {
            0 => 0,
            lost => lost + WINDOW,
        }
    }
    pub fn restore_host_logits(&mut self, logits: &[f32]) -> Result<(), String> {
        if logits.len() != V {
            return Err("Muse Glimmer logits length mismatch".into());
        }
        self.logits.copy_from_slice(logits);
        Ok(())
    }
}

#[test]
fn verify_width_follows_the_kv_format_unless_set() {
    use ExecMode::{Exact, Fast};
    assert_eq!(full_width(Fast, true, false, None), 64);
    assert_eq!(full_width(Fast, true, true, None), 32);
    for nvfp4_kv in [false, true] {
        for width in [16, 32, 48, 64] {
            assert_eq!(full_width(Fast, true, nvfp4_kv, Some(width)), width);
        }
        for width in [None, Some(64)] {
            assert_eq!(full_width(Exact, true, nvfp4_kv, width), 16);
            assert_eq!(full_width(Fast, false, nvfp4_kv, width), 16);
        }
    }
}

#[test]
fn muse_glimmer_shortlist_requires_merge_ordered_ids() {
    let alphabet: Vec<char> = (0..256).filter_map(|i| char::from_u32(256 + i)).collect();
    let mut vocab = serde_json::Map::new();
    let mut merges = Vec::new();
    for (i, c) in alphabet.iter().enumerate() {
        vocab.insert(c.to_string(), i.into());
    }
    let mut pieces: Vec<String> = alphabet.iter().map(char::to_string).collect();
    for id in 256..CONTROL {
        // Append one character to an earlier piece; every result is new.
        let (left, right) = (&pieces[id / 256 - 1], alphabet[id % 256]);
        let piece = format!("{left}{right}");
        merges.push(serde_json::json!([left, right.to_string()]));
        vocab.insert(piece.clone(), id.into());
        pieces.push(piece);
    }
    let mut tok = serde_json::json!({"model":{"type":"BPE","vocab":vocab,"merges":merges}});
    assert_eq!(shortlist_rows(&tok, DEFAULT_SHORTLIST).unwrap(), 131_072);
    for rows in [0, 2048, 131_073, V + 8] {
        assert!(shortlist_rows(&tok, rows).is_err());
    }
    tok["model"]["merges"].as_array_mut().unwrap().swap(5, 900);
    assert!(shortlist_rows(&tok, DEFAULT_SHORTLIST).is_err());
}

#[test]
#[ignore = "requires GB10, MUSE_GLIMMER_DIR and MUSE_GLIMMER_ASSISTANT"]
fn muse_glimmer_settles_verified_branches() {
    let dir = std::env::var_os("MUSE_GLIMMER_DIR").unwrap();
    let draft = std::env::var_os("MUSE_GLIMMER_ASSISTANT").unwrap();
    let ctx = CudaContext::primary(&bare_cuda::CudaDevice::get(0).unwrap()).unwrap();
    let guard = MemoryGuard::new(Default::default());
    let mut engine = MuseGlimmerEngine::load_with_dflash2(
        Path::new(&dir),
        ctx,
        &guard,
        2176,
        Path::new(&draft),
        0,
    )
    .unwrap();
    // The second prompt crosses the local ring's wrap inside the verified tile.
    let long: Vec<u32> = (0..WINDOW as u32 + 24)
        .map(|i| (i * 131 + 43) % 190_111)
        .collect();
    for prompt in [&[954, 7963, 323, 11698, 373][..], &long] {
        engine.reset_caches().unwrap();
        // Sequential reference for anchor, alt, successor, correction.
        let mut ids = vec![engine.prefill(prompt).unwrap()];
        let mut logits = Vec::new();
        for i in 0..6 {
            ids.push(engine.prefill(&ids[i..=i]).unwrap());
            logits.push(engine.logits().to_vec());
        }
        let [anchor, a, b, c, ..] = ids[..] else {
            unreachable!()
        };
        // Wrong guesses first, then the correct chain on alternating rows.
        let rows = [
            (anchor, -1),
            ((a + 1) % V as u32, 0),
            (a, 0),
            (42, 1),
            ((b + 1) % V as u32, 2),
            (b, 2),
            (123, 4),
            (c, 5),
        ];
        let mut step = Step {
            pos: prompt.len() as i32,
            rows: rows.len() as i32,
            ..Default::default()
        };
        for r in 0..STEP_ROWS {
            step.parent[r] = -1;
            step.anc[r] = [r as u8; STEP_ROWS];
            let Some(&(id, parent)) = rows.get(r) else {
                continue;
            };
            (step.ids[r], step.parent[r]) = (id as i32, parent);
            if parent >= 0 {
                let depth = step.depth[parent as usize] as usize + 1;
                step.anc[r] = step.anc[parent as usize];
                step.anc[r][depth..].fill(r as u8);
                step.depth[r] = depth as i32;
            }
        }
        let start = |engine: &mut MuseGlimmerEngine| {
            engine.reset_caches().unwrap();
            engine.prefill(prompt).unwrap();
            engine.resident.push(anchor);
            let settle = engine.begin(prompt.len(), &[anchor]).unwrap();
            assert_eq!(settle, 0);
            engine.stream.synchronize().unwrap();
            step.write(engine.step).unwrap();
            assert_eq!(engine.score(0, false, DRAFT_B, false).unwrap(), a);
        };
        start(&mut engine);
        for i in 1..4 {
            assert_eq!(engine.decode_step(ids[i]).unwrap(), ids[i + 1]);
            assert!(engine.logits() == logits[i], "logits differ at {i}");
        }
        assert_eq!(engine.tile.as_ref().unwrap().path, [0, 2, 5, 7]);
        assert_eq!(engine.dflash2_rounds(), 1);
        // The next tile runs on the settled rings.
        assert_eq!(engine.decode_step(ids[4]).unwrap(), ids[5]);
        assert!(engine.logits() == logits[4]);
        assert_eq!(engine.dflash2_rounds(), 2);
        // Abandon the path after one accepted token.
        start(&mut engine);
        assert_eq!(engine.greedy_step(a, 8).unwrap(), b);
        let other = engine.greedy_step(42, 1).unwrap();
        engine.reset_caches().unwrap();
        let prefix = [prompt, &[anchor, a, 42]].concat();
        assert_eq!(engine.prefill(&prefix).unwrap(), other);
    }
}

#[cfg(test)]
mod xray_tests {
    use super::*;
    use crate::xray::{Report, Tracker};
    use Source::{Dflash2, Lookup, Target};

    /// `(parent, token)` rows after the anchor 7.
    fn tile(rows: &[(i32, i32)], lookup: bool, grafts: u64) -> Tile {
        let mut step = Step {
            rows: rows.len() as i32 + 1,
            ..Default::default()
        };
        (step.ids[0], step.parent[0]) = (7, -1);
        for (i, &(parent, id)) in rows.iter().enumerate() {
            (step.parent[i + 1], step.ids[i + 1]) = (parent, id);
        }
        Tile {
            step,
            path: vec![0],
            lookup,
            grafts,
            offset: 0,
        }
    }

    /// Emits the prediction 7 of a prompt, then `tokens` from `tile`. Checks that the X-Ray
    /// calls a token proposed exactly if the engine follows it.
    fn trace(mut tile: Tile, tokens: &[u32]) -> Vec<Report<u32>> {
        let tap = Tap::new(Arc::new(AtomicUsize::new(1)));
        let mut tracker = Tracker::new(tap.clone());
        let mut reports = Vec::new();
        tracker.token(7, 7, &mut |_| {});
        tap.publish(|| tile.proposal());
        let followed = tokens
            .iter()
            .take_while(|&&token| tile.advance(token))
            .count();
        for &token in tokens {
            tracker.token(token, token, &mut |report| reports.push(report));
        }
        // The caller stops here, as on EOS or its token budget.
        tracker.finish(&mut |report| reports.push(report));
        for report in &mut reports {
            if let Report::Round { ms, tokens, .. } = report {
                *ms = None;
                assert_eq!(
                    tokens
                        .iter()
                        .filter(|(_, source)| *source != Target)
                        .count(),
                    followed
                );
            }
        }
        reports
    }

    fn round(tokens: &[(u32, Source)], proposed: usize, rejected: Option<u32>) -> Report<u32> {
        Report::Round {
            round: 1,
            tokens: tokens.to_vec(),
            proposed,
            rejected,
            ms: None,
        }
    }

    #[test]
    fn follows_count_as_dflash2_until_a_mismatch() {
        let draft = Report::Draft {
            round: 1,
            source: Dflash2,
            ids: vec![1, 2, 3],
        };
        let chain = [(0, 1), (1, 2), (2, 3)];
        assert_eq!(
            trace(tile(&chain, false, 0), &[1, 2, 9]),
            [
                draft.clone(),
                round(&[(1, Dflash2), (2, Dflash2), (9, Target)], 3, Some(3))
            ]
        );
        // A leaf has nothing to reject.
        assert_eq!(
            trace(tile(&chain, false, 0), &[1, 2, 3, 9]),
            [
                draft,
                round(
                    &[(1, Dflash2), (2, Dflash2), (3, Dflash2), (9, Target)],
                    3,
                    None
                )
            ]
        );
    }

    #[test]
    fn grafted_rows_come_from_the_lookup() {
        // 7 -> 1 -> 2, and the grafts 7 -> 5 -> 6 in rows 3 and 4.
        let rows = [(0, 1), (1, 2), (0, 5), (3, 6)];
        let grafts = 1 << 3 | 1 << 4;
        let draft = Report::Draft {
            round: 1,
            source: Dflash2,
            ids: vec![1, 2],
        };
        assert_eq!(
            trace(tile(&rows, false, grafts), &[5, 6, 9]),
            [
                draft.clone(),
                round(&[(5, Lookup), (6, Lookup), (9, Target)], 4, None)
            ]
        );
        assert_eq!(
            trace(tile(&rows, false, grafts), &[1, 9]),
            [draft, round(&[(1, Dflash2), (9, Target)], 4, Some(2))]
        );
    }

    #[test]
    fn copied_tiles_come_from_the_lookup() {
        for (lookup, grafts) in [(true, 0), (false, 1)] {
            assert_eq!(
                trace(tile(&[(0, 1), (1, 2)], lookup, grafts), &[1, 9]),
                [
                    Report::Draft {
                        round: 1,
                        source: Lookup,
                        ids: vec![1, 2]
                    },
                    round(&[(1, Lookup), (9, Target)], 2, Some(2)),
                ]
            );
        }
    }

    #[test]
    fn a_stop_inside_a_tile_flushes_its_tokens() {
        let reports = trace(tile(&[(0, 1), (1, 2), (2, 3)], false, 0), &[1, 2]);
        assert_eq!(reports[1], round(&[(1, Dflash2), (2, Dflash2)], 3, None));
        assert_eq!(
            trace(tile(&[], false, 0), &[4]),
            [round(&[(4, Target)], 0, None)]
        );
    }
}
