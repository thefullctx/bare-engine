//! Qwen4 target engine and a GPU-GEMM reference backend.

use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use bare_cuda::fp8_kernels::Fp8DenseKernels;
use bare_cuda::kernels::InklingKernels;
use bare_cuda::qwen4_kernels::SurvivorCut;
use bare_cuda::{CudaContext, CudaDevice, CudaStream, DeviceBuffer};

use bare_runtime::mem_guard::MemoryGuard;
use bare_runtime::vmm_budget::{VmmBudgetPolicy, VmmBudgetTracker};

use crate::dflash2::DFlash2Engine;
use crate::engine::{argmax_f32, AcceptOutcome, QWEN4_MAX_PREFILL_B, MAX_VERIFY_B};
use crate::model_engine::{BareModelEngine, SpecTargetEngine, SpecTargetHead, TapSink};
use crate::qwen3_moe::ShardedSafetensors;
use crate::qwen4_cache::{
    Qwen4CacheMetadata, Qwen4DeviceStateView, Qwen4DrafterStateView, Qwen4Snapshot,
};
use crate::qwen4_config::{Qwen4Config, Qwen4LayerKind, TEXT_PREFIX};
use crate::qwen4_cuda_backend::{
    configured_prefill_rows_from_env, validate_prefill_rows, CudaQwen4Backend, LaneReservations,
};
use crate::qwen4_spec::{Qwen4SpecTarget, SurvivorRows};
use crate::safetensors::{DType, TensorView};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Qwen4TapMode {
    AttnHcMixInput,
    #[default]
    AttnHcMixNext,
    StreamMean,
    Stream0,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ExpertMode {
    W4A16,
    W4A4,
}

/// Allocations made after the target is loaded. Reserve them when choosing
/// scratch capacity, before any lane can spend another lane's headroom.
#[derive(Default)]
pub struct Qwen4Startup<'a> {
    pub drafter: Option<(&'a Path, &'a crate::DFlash2Config)>,
    pub shortlist: Option<&'a crate::DraftShortlist>,
    pub lora: &'a [crate::lora::LoraAdapterSpec],
    pub merge: bool,
}

fn tap_bytes(config: &Qwen4Config, context: usize, layers: usize) -> Result<usize, String> {
    context.min(QWEN4_MAX_PREFILL_B).checked_mul(layers)
        .and_then(|n| n.checked_mul(config.hidden_size))
        .and_then(|n| n.checked_mul(2))
        .map(|n| n.max(16))
        .ok_or_else(|| "Qwen4 tap size overflow".into())
}

/// First absolute sequence position that is still live in a DFlash2 context ring of
/// `ctx_ring_len` rows after prefilling `len` tokens.
///
/// The ring is indexed by `position % ctx_ring_len`, so every row strictly before this
/// boundary is overwritten by a later prefill token before decode starts. Those rows
/// never need a `commit_context` call at all; the final `ctx_ring_len` rows reproduce
/// the exact ring contents the unwindowed prefill would have left behind.
pub fn dflash2_live_window_start(len: usize, ctx_ring_len: usize) -> usize {
    len.saturating_sub(ctx_ring_len)
}

impl<'a> Qwen4Startup<'a> {
    /// DFlash2, shortlist and tap reservations across all lanes. Only the
    /// read-only weight arenas are shared by the paged serving backend.
    pub fn draft_reservation(
        dir: &Path,
        config: &Qwen4Config,
        context: usize,
        fp8: bool,
        shortlist: usize,
        lanes: usize,
    ) -> Result<u64, String> {
        let draft = crate::DFlash2Config::from_dir(dir)?;
        let lane = draft.qwen4_device_bytes(dir, context, config.vocab_size, fp8, shortlist)?;
        let shared = if lanes > 1 {
            draft.qwen4_shared_bytes(dir, fp8)?
        } else {
            0
        };
        let taps = tap_bytes(config, context, draft.num_taps())?;
        lane.checked_sub(shared)
            .and_then(|n| n.checked_add(taps))
            .and_then(|n| n.checked_mul(lanes.max(1)))
            .and_then(|n| n.checked_add(shared))
            .map(|n| n as u64)
            .ok_or_else(|| "invalid Qwen4 draft reservation".into())
    }

    pub(crate) fn reservations(
        &self,
        config: &Qwen4Config,
        context: usize,
        fp8: bool,
        taps: usize,
        page_size: Option<usize>,
    ) -> Result<LaneReservations<'a>, String> {
        let draft_bytes = match self.drafter {
            Some((dir, cfg)) => cfg.qwen4_device_bytes(
                dir, context, config.vocab_size, fp8,
                self.shortlist.map_or(0, |sl| sl.token_ids().len()),
            )?,
            None => 0,
        };
        Ok(LaneReservations {
            page_size,
            tap_bytes: tap_bytes(config, context, taps)?,
            draft_bytes,
            shared_draft_bytes: match self.drafter {
                Some((dir, cfg)) if page_size.is_some() => cfg.qwen4_shared_bytes(dir, fp8)?,
                _ => 0,
            },
            lora: self.lora,
            merge: self.merge,
        })
    }
}

pub struct Qwen4Batch {
    /// Row-major [tokens, vocabulary].
    pub logits: Vec<f32>,
    /// BF16 [tokens, tap layers, hidden].
    pub taps: Vec<u16>,
    pub qsa_max_attended: usize,
}

/// A backend owns the committed and tentative model state. Verify must start at
/// the committed position and retain state for every possible accepted prefix.
/// Its taps describe the verify input tokens, in input order.
pub trait Qwen4Backend: Send {
    fn ctx(&self) -> &CudaContext;
    fn stream(&self) -> &CudaStream;
    fn common_kernels(&self) -> &InklingKernels;
    fn fp8_kernels(&self) -> Option<&Fp8DenseKernels> {
        None
    }
    fn embed_ptr(&self) -> u64;
    fn unembed_ptr(&self) -> u64;
    fn fp8_unembed(&self) -> Option<(u64, u64)> {
        None
    }

    fn reset(&mut self) -> Result<(), String>;
    fn configure_taps(&mut self, _ptr: u64, _layers: &[usize], _mode: Qwen4TapMode) {}
    fn prewarm_verify(&mut self, _widths: &[usize]) -> Result<(), String> {
        Ok(())
    }
    fn prewarm_accept(&mut self, _widths: &[(usize, bool)]) -> Result<(), String> {
        Ok(())
    }
    fn forward(
        &mut self,
        tokens: &[u32],
        tap_layers: &[usize],
        tap_mode: Qwen4TapMode,
        verify: bool,
    ) -> Result<Qwen4Batch, String>;
    fn commit(&mut self, count: usize) -> Result<(), String>;

    /// Sparse view of the last verified block's logits (see [`Qwen4SpecTarget`]); `None` when
    /// the backend keeps its logits on the host. Does not disturb the tentative state.
    fn verify_survivors(&mut self, _cut: SurvivorCut) -> Result<Option<SurvivorRows>, String> {
        Ok(None)
    }

    /// True when the backend implements [`Self::forward_device`]; the engine then keeps
    /// activations, taps, logits and argmax on the GPU.
    fn device_resident(&self) -> bool {
        false
    }
    /// Device-resident forward. Taps are written straight to `taps`
    /// (`[tokens, tap layers, hidden]` BF16); logits stay on the device.
    fn forward_device(
        &mut self,
        _tokens: &[u32],
        _tap_layers: &[usize],
        _tap_mode: Qwen4TapMode,
        _kind: Qwen4StepKind,
        _taps: u64,
    ) -> Result<Qwen4DeviceStep, String> {
        Err("Qwen4 backend has no device-resident path".into())
    }
    /// f32 `[vocab]` logits of the last committed token (device).
    fn committed_logits(&self) -> Option<u64> {
        None
    }
    /// Raw device addresses of the committed sequence state (snapshot / `.bssd` hook).
    fn state_view(&self) -> Option<Qwen4DeviceStateView> {
        None
    }
    /// Backs the state behind [`Self::state_view`] for a sequence of `tokens` tokens. Call
    /// before writing such a sequence there: its KV may only have memory for the longest
    /// sequence so far.
    fn prepare_restore(&self, _tokens: usize) -> Result<(), String> {
        Ok(())
    }
    /// Reserved and committed bytes of backend-owned KV slabs, if any.
    fn vmm_stats(&self) -> Option<bare_cuda::vmm::VmmSlabStats> {
        None
    }
    /// Commits denied by the budget of those slabs.
    fn vmm_denied_total(&self) -> u64 {
        0
    }
    /// The state behind [`Self::state_view`] was overwritten with a sequence of `pos` tokens.
    fn restored(&mut self, _pos: usize) -> Result<(), String> {
        Err("Qwen4 backend cannot restore device state".into())
    }
    /// Enables or disables CUDA graph replay (eager launches are bit-identical).
    fn set_cuda_graphs(&mut self, _on: bool) {}
    fn set_exec_mode(&mut self, mode: crate::ExecMode) -> Result<(), String> {
        if mode == crate::ExecMode::Exact {
            Ok(())
        } else {
            Err("FAST prefill requires the CUDA backend".into())
        }
    }
    /// Enables or disables skipping the last layer's unread tail on non-final prefill
    /// chunks (on by default; output is bit-identical either way).
    fn set_skip_unused_tail(&mut self, _on: bool) {}
    /// Rebinds the sequence state to a paged serving lane (see
    /// [`crate::qwen4_batch::Qwen4PagedEngine`]).
    fn bind_serving_state(
        &mut self,
        _state: Qwen4DeviceStateView,
        _qsa: Vec<bare_cuda::qwen4_kernels::QsaCache>,
    ) -> Result<(), String> {
        Err("this Qwen4 backend cannot bind paged serving state".into())
    }
    /// Loads PEFT LoRA adapters (dynamic, active = base) or merges exactly one.
    fn load_lora(
        &mut self,
        specs: &[crate::lora::LoraAdapterSpec],
        _merge_static: bool,
    ) -> Result<Vec<crate::lora::LoraAdapterInfo>, String> {
        if specs.is_empty() {
            Ok(Vec::new())
        } else {
            Err("this Qwen4 backend does not support LoRA adapters (use the CUDA backend)".into())
        }
    }
    /// Activates a loaded adapter (`None` = base) without recapturing graphs.
    fn select_lora(&mut self, name: Option<&str>) -> Result<crate::lora::AdapterFingerprint, String> {
        match name {
            None => Ok(crate::lora::BASE_ADAPTER_FP),
            Some(n) => Err(format!("model_not_found: LoRA adapter {n:?} is not loaded")),
        }
    }
    fn lora_bank(&self) -> Option<&crate::lora::LoraBank> {
        None
    }
    /// CUDA graphs captured so far (instrumentation: adapter switches must not add any).
    fn graph_captures(&self) -> usize {
        0
    }
    /// Internal test-only prefill pass instrumentation for capacity experiments.
    fn prefill_pass_stats(&self) -> Option<Qwen4PrefillPassStats> {
        None
    }
    /// Waits for all queued device work.
    fn sync(&self) -> Result<(), String> {
        self.stream().synchronize().map_err(cuda_err)
    }
}

/// Internal test-only instrumentation recording outer prefill capacity and forward-pass widths.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Qwen4PrefillPassStats {
    pub requested_prefill_rows: usize,
    pub active_prefill_rows: usize,
    pub fallback_to_512: bool,
    pub passes_wide: usize,
    pub passes_512: usize,
    pub passes_tail: usize,
    pub last_passes: Vec<usize>,
}

/// What a device-resident forward computes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Qwen4StepKind {
    /// Committing prefill chunk. `full_logits` keeps every row's logits (tests / scoring);
    /// otherwise only the last row is projected.
    Prefill { full_logits: bool },
    /// One committing token (single CUDA graph).
    Decode,
    /// Tentative block (M <= 8); state is untouched until `commit`.
    Verify,
    /// Tentative parent-before-child tree block (M <= 8); state is untouched.
    VerifyTree { parents: [i32; MAX_VERIFY_B] },
    /// Verify + device-side greedy acceptance + commit (single CUDA graph).
    VerifyAccept { budget: usize },
    /// Single-pass tree verify + device-side greedy tree acceptance + path-compacting commit.
    VerifyAcceptTree {
        parents: [i32; MAX_VERIFY_B],
        budget: usize,
    },
}

/// Result of a device-resident forward.
pub struct Qwen4DeviceStep {
    /// Greedy argmax of each verified row, of the committed row otherwise (accepted rows only
    /// for `VerifyAccept` / `VerifyAcceptTree`).
    pub argmax: Vec<u32>,
    /// Accepted tree node indices `0..accepted` for `VerifyAcceptTree` (empty otherwise).
    pub path: Vec<usize>,
    /// Device f32 logits `[logit_rows, vocab]`, valid until the next forward.
    pub logits: u64,
    pub logit_rows: usize,
    pub accepted: Option<usize>,
    pub qsa_max_attended: usize,
}

/// Host logits, or device rows copied to the host on first use.
#[derive(Default)]
struct Logits {
    host: OnceLock<Result<Vec<f32>, String>>,
    dev: u64,
    rows: usize,
}

fn checked_logits_len(rows: usize, vocab: usize) -> Result<usize, String> {
    if rows == 0 || vocab == 0 {
        return Err("Qwen4 backend returned an empty logits row".into());
    }
    rows.checked_mul(vocab)
        .ok_or_else(|| "Qwen4 logits row size overflow".into())
}

fn remaining_capacity(max_seq_len: usize, pos: usize, len: usize) -> Result<usize, String> {
    let remaining = max_seq_len
        .checked_sub(pos)
        .ok_or_else(|| "Qwen4 position exceeds the context limit".to_string())?;
    if len > remaining {
        return Err("Qwen4 input exceeds the remaining context capacity".into());
    }
    Ok(remaining)
}

fn first_argmax(argmax: &[u32], vocab: usize) -> Result<u32, String> {
    let token = *argmax
        .first()
        .ok_or_else(|| "Qwen4 device returned no argmax token".to_string())?;
    if token as usize >= vocab {
        return Err(format!("Qwen4 device returned out-of-range token {token}"));
    }
    Ok(token)
}

impl Logits {
    fn host(values: Vec<f32>) -> Self {
        let host = OnceLock::new();
        let _ = host.set(Ok(values));
        Self {
            host,
            dev: 0,
            rows: 0,
        }
    }
    fn device(dev: u64, rows: usize) -> Self {
        Self {
            host: OnceLock::new(),
            dev,
            rows,
        }
    }
    fn get(
        &self,
        vocab: usize,
        ctx: &CudaContext,
        stream: &CudaStream,
    ) -> Result<&[f32], String> {
        let result = self.host.get_or_init(|| {
            if self.dev == 0 || self.rows == 0 {
                return Err("Qwen4 logits are not available".into());
            }
            ctx.set_current().map_err(|e| e.to_string())?;
            let len = checked_logits_len(self.rows, vocab)?;
            let byte_len = len
                .checked_mul(4)
                .ok_or_else(|| "Qwen4 logits byte length overflow".to_string())?;
            let mut out = vec![0.0f32; len];
            // SAFETY: `out` is contiguous `f32` storage of `byte_len` bytes on little-endian targets.
            let raw = unsafe {
                std::slice::from_raw_parts_mut(out.as_mut_ptr().cast::<u8>(), byte_len)
            };
            bare_cuda::copy_from_device_on_stream(raw, self.dev, stream)
                .map_err(|e| e.to_string())?;
            Ok(out)
        });
        match result {
            Ok(values) => Ok(values.as_slice()),
            Err(error) => Err(error.clone()),
        }
    }
}

pub struct Qwen4Engine {
    prefill_counter: Option<Arc<AtomicU64>>,
    taps: DeviceBuffer,
    backend: Box<dyn Qwen4Backend>,
    config: Qwen4Config,
    tap_layers: Vec<usize>,
    tap_mode: Qwen4TapMode,
    max_seq_len: usize,
    prefix: Vec<u32>,
    /// Logits of the last committed token.
    committed: Logits,
    /// Every row of the last forward block (verify rows, or prefill rows when kept).
    rows: Logits,
    /// `rows` describes the committed prefix (a full-logits prefill).
    rows_committed: bool,
    pending: Vec<u32>,
    max_attended: usize,
    device: bool,
    full_prefill_logits: bool,
    /// Adapter the committed prefix was computed with ([`LORA_MIXED_FP`] when it changed
    /// mid-sequence); prefix reuse requires it to equal the active adapter.
    resident_lora_fp: crate::lora::AdapterFingerprint,
    /// Adapter requests of the paged serving lane wrapping this engine.
    lora_switch: Option<Arc<LoraSwitch>>,
    /// Graphs to capture once a paged lane binds its state: accept widths, verify widths.
    paged_prewarm: Option<PagedPrewarm>,
}

/// Verify-accept `(width, tree)` and verify widths to capture once a paged lane is bound.
type PagedPrewarm = (Vec<(usize, bool)>, Vec<usize>);

/// Adapter selection of a paged serving lane, whose engine lives inside a
/// [`crate::qwen4_batch::Qwen4PagedLane`]: the lane validates a request and answers with its
/// fingerprint at once; the engine applies it (a slot-table copy, no graph recapture)
/// before its next forward, and reports it as active meanwhile.
pub struct LoraSwitch {
    /// Loaded adapters (name, fingerprint) in load order.
    catalog: Vec<(String, crate::lora::AdapterFingerprint)>,
    merged: bool,
    pending: Mutex<Option<(Option<String>, crate::lora::AdapterFingerprint)>>,
}

impl LoraSwitch {
    fn new(infos: &[crate::lora::LoraAdapterInfo], merged: bool) -> Self {
        Self {
            catalog: infos
                .iter()
                .map(|i| (i.name.clone(), i.fingerprint))
                .collect(),
            merged,
            pending: Mutex::new(None),
        }
    }

    fn request(&self, name: Option<&str>) -> Result<crate::lora::AdapterFingerprint, String> {
        let found = |n: &str| self.catalog.iter().find(|(c, _)| c == n).map(|(_, fp)| *fp);
        let fp = match (name, self.merged) {
            (None, true) => return Err("cannot deselect a statically merged LoRA".into()),
            (None, false) => crate::lora::BASE_ADAPTER_FP,
            (Some(n), _) => found(n)
                .ok_or_else(|| format!("model_not_found: LoRA adapter {n:?} is not loaded"))?,
        };
        if !self.merged {
            *self
                .pending
                .lock()
                .map_err(|_| "Qwen4 LoRA switch poisoned")? = Some((name.map(str::to_owned), fp));
        }
        Ok(fp)
    }

    fn pending_fp(&self) -> Option<crate::lora::AdapterFingerprint> {
        self.pending
            .lock()
            .ok()
            .and_then(|p| p.as_ref().map(|(_, fp)| *fp))
    }

    fn take(&self) -> Option<Option<String>> {
        self.pending
            .lock()
            .ok()
            .and_then(|mut p| p.take())
            .map(|(n, _)| n)
    }
}

/// Resident-prefix marker for a sequence committed under more than one adapter.
pub const LORA_MIXED_FP: crate::lora::AdapterFingerprint = [0xFF; 16];

impl Qwen4Engine {
    pub fn from_backend(
        config: Qwen4Config,
        mut backend: Box<dyn Qwen4Backend>,
        max_seq_len: usize,
        tap_layers: Vec<usize>,
        tap_mode: Qwen4TapMode,
    ) -> Result<Self, String> {
        if config.eos_token_ids.is_empty()
            || config
                .eos_token_ids
                .iter()
                .any(|&id| id as usize >= config.vocab_size)
        {
            return Err("Qwen4 EOS IDs must be in the target vocabulary".into());
        }
        if max_seq_len == 0
            || max_seq_len > config.max_position_embeddings
            || tap_layers
                .iter()
                .any(|&layer| layer >= config.num_hidden_layers)
        {
            return Err("invalid Qwen4 context length or tap layer".into());
        }
        backend.ctx().set_current().map_err(cuda_err)?;
        let bytes = tap_bytes(&config, max_seq_len, tap_layers.len())?;
        let taps = DeviceBuffer::alloc(bytes).map_err(cuda_err)?;
        backend.configure_taps(taps.as_device_ptr(), &tap_layers, tap_mode);
        let device = backend.device_resident();
        Ok(Self {
            prefill_counter: None,
            taps,
            backend,
            config,
            tap_layers,
            tap_mode,
            max_seq_len,
            prefix: Vec::new(),
            committed: Logits::default(),
            rows: Logits::default(),
            rows_committed: false,
            pending: Vec::new(),
            max_attended: 0,
            device,
            full_prefill_logits: false,
            resident_lora_fp: crate::lora::BASE_ADAPTER_FP,
            lora_switch: None,
            paged_prewarm: None,
        })
    }

    /// Loads the GPU weights (`fp8_dense`: rowwise-E4M3 dense matrices) and runs every layer
    /// on the handwritten `sm_121a` kernels with CUDA-graph decode / verify.
    #[allow(clippy::too_many_arguments)]
    pub fn load_cuda(
        dir: &Path,
        ctx: CudaContext,
        max_seq_len: usize,
        fp8_dense: bool,
        experts: ExpertMode,
        tap_layers: Vec<usize>,
        tap_mode: Qwen4TapMode,
        guard: &MemoryGuard,
    ) -> Result<Self, String> {
        Self::load_cuda_planned(
            dir, ctx, max_seq_len, fp8_dense, experts, tap_layers, tap_mode, guard,
            configured_prefill_rows_from_env()?, Qwen4Startup::default(),
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn load_cuda_planned(
        dir: &Path,
        ctx: CudaContext,
        max_seq_len: usize,
        fp8_dense: bool,
        experts: ExpertMode,
        tap_layers: Vec<usize>,
        tap_mode: Qwen4TapMode,
        guard: &MemoryGuard,
        rows: usize,
        startup: Qwen4Startup<'_>,
    ) -> Result<Self, String> {
        validate_prefill_rows(rows)?;
        let weights = CudaQwen4Backend::load_weights(dir, &ctx, fp8_dense, guard)?;
        let config = weights.config.clone();
        let reserve = startup.reservations(&config, max_seq_len, fp8_dense, tap_layers.len(), None)?;
        let plan = CudaQwen4Backend::plan_prefill(
            &weights, max_seq_len, experts, guard, false, rows, 1, reserve,
        )?;
        let backend = CudaQwen4Backend::from_plan(weights, ctx, guard, &plan)?;
        Self::from_backend(config, Box::new(backend), max_seq_len, tap_layers, tap_mode)
    }

    /// Loads a target with headroom reserved for the configured runtime.
    pub fn load_cuda_for_runtime(
        dir: &Path,
        ordinal: i32,
        max_seq_len: usize,
        fp8_dense: bool,
        tap_mode: Qwen4TapMode,
        guard: &MemoryGuard,
        startup: Qwen4Startup<'_>,
    ) -> Result<Self, String> {
        let device = CudaDevice::get(ordinal).map_err(cuda_err)?;
        let ctx = CudaContext::primary(&device).map_err(cuda_err)?;
        let taps = startup.drafter.map_or_else(Vec::new, |(_, cfg)| cfg.target_layer_ids.clone());
        Self::load_cuda_planned(
            dir, ctx, max_seq_len, fp8_dense, ExpertMode::W4A4, taps, tap_mode, guard,
            configured_prefill_rows_from_env()?, startup,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn load_cuda_on_device(
        dir: &Path,
        ordinal: i32,
        max_seq_len: usize,
        fp8_dense: bool,
        experts: ExpertMode,
        tap_layers: Vec<usize>,
        tap_mode: Qwen4TapMode,
        guard: &MemoryGuard,
    ) -> Result<Self, String> {
        let device = CudaDevice::get(ordinal).map_err(cuda_err)?;
        let ctx = CudaContext::primary(&device).map_err(cuda_err)?;
        Self::load_cuda(
            dir,
            ctx,
            max_seq_len,
            fp8_dense,
            experts,
            tap_layers,
            tap_mode,
            guard,
        )
    }

    /// Internal test-only constructor selecting an explicit outer prefill capacity
    /// (`512`, `1024`, `2048`, `4096`, or `8192` rows).
    #[allow(clippy::too_many_arguments)]
    pub fn load_cuda_on_device_with_prefill_rows(
        dir: &Path,
        ordinal: i32,
        max_seq_len: usize,
        fp8_dense: bool,
        experts: ExpertMode,
        tap_layers: Vec<usize>,
        tap_mode: Qwen4TapMode,
        guard: &MemoryGuard,
        prefill_rows: usize,
    ) -> Result<Self, String> {
        let device = CudaDevice::get(ordinal).map_err(cuda_err)?;
        let ctx = CudaContext::primary(&device).map_err(cuda_err)?;
        Self::load_cuda_planned(
            dir, ctx, max_seq_len, fp8_dense, experts, tap_layers, tap_mode, guard,
            prefill_rows, Qwen4Startup::default(),
        )
    }

    /// Internal test-only prefill dispatch statistics from the device backend.
    pub fn prefill_pass_stats(&self) -> Option<Qwen4PrefillPassStats> {
        self.backend.prefill_pass_stats()
    }

    /// Keep every prefill row's logits for [`Self::logits_rows`] (device backends otherwise
    /// project only the last row).
    pub fn set_full_prefill_logits(&mut self, on: bool) {
        self.full_prefill_logits = on;
    }

    /// Select numerics before computing any prefix; [`crate::ExecMode::Exact`] is the default.
    /// On `--fp8-dense` weights, FAST also runs the prefill (`M > 8`) projections with E4M3
    /// activations (W8A8). Unlike the reordered FAST kernels, that lowers activation precision.
    pub fn set_exec_mode(&mut self, mode: crate::ExecMode) -> Result<(), String> {
        if !self.prefix.is_empty() || !self.pending.is_empty() {
            return Err("reset Qwen4 state before switching execution mode".into());
        }
        self.backend.set_exec_mode(mode)
    }

    /// Enables or disables CUDA graph replay of the device backend.
    pub fn set_cuda_graphs(&mut self, on: bool) {
        self.backend.set_cuda_graphs(on);
    }

    /// See [`Qwen4Backend::set_skip_unused_tail`]; for parity tests.
    pub fn set_skip_unused_tail(&mut self, on: bool) {
        self.backend.set_skip_unused_tail(on);
    }

    pub fn ctx(&self) -> &CudaContext {
        self.backend.ctx()
    }
    pub fn stream(&self) -> &CudaStream {
        self.backend.stream()
    }

    /// Committed token history.
    pub fn tokens(&self) -> &[u32] {
        &self.prefix
    }

    /// Device addresses of the committed state, plus the drafter ring when given.
    pub fn state_view(
        &self,
        drafter: Option<&DFlash2Engine>,
    ) -> Result<Qwen4DeviceStateView, String> {
        let mut view = self
            .backend
            .state_view()
            .ok_or("Qwen4 backend does not expose device state")?;
        if !self.pending.is_empty() {
            return Err("Qwen4 state view requested with an uncommitted verify block".into());
        }
        view.drafter = drafter.map(|d| {
            let ring = d.ctx_ring_len();
            let full = d.ssd_ctx_regions(usize::MAX, ring);
            Qwen4DrafterStateView {
                k_ptrs: full.iter().step_by(2).map(|r| r.0).collect(),
                v_ptrs: full.iter().skip(1).step_by(2).map(|r| r.0).collect(),
                row_bytes: full.first().map_or(0, |r| r.1 / ring.max(1)),
                ring_len: ring,
            }
        });
        self.backend.sync()?;
        Ok(view)
    }

    /// Bit-exact host capture of the committed state (and the DFlash2 ring KV).
    pub fn capture_snapshot(
        &self,
        drafter: Option<&DFlash2Engine>,
        meta: Qwen4CacheMetadata,
    ) -> Result<Qwen4Snapshot, String> {
        let view = self.state_view(drafter)?;
        Qwen4Snapshot::capture_from_device(&view, &self.prefix, &meta, None)
    }

    /// Restores a snapshot taken by [`Self::capture_snapshot`] (same drafter presence).
    pub fn restore_snapshot(
        &mut self,
        snap: &Qwen4Snapshot,
        drafter: Option<&mut DFlash2Engine>,
    ) -> Result<(), String> {
        self.pending.clear();
        self.prepare_restore(snap.pos)?;
        let mut view = self.state_view(drafter.as_deref())?;
        snap.restore_to_device(&mut view)?;
        self.adopt_restored(snap.tokens.clone())
    }

    /// See [`Qwen4Backend::prepare_restore`].
    pub fn prepare_restore(&self, tokens: usize) -> Result<(), String> {
        self.backend.prepare_restore(tokens)
    }

    /// See [`Qwen4Backend::vmm_stats`].
    pub fn vmm_stats(&self) -> Option<bare_cuda::vmm::VmmSlabStats> {
        self.backend.vmm_stats()
    }

    /// See [`Qwen4Backend::vmm_denied_total`].
    pub fn vmm_denied_total(&self) -> u64 {
        self.backend.vmm_denied_total()
    }

    /// Adopts a state written through [`Self::state_view`] (L1 snapshot or `.bssd` L2)
    /// after [`Self::prepare_restore`].
    pub fn adopt_restored(&mut self, tokens: Vec<u32>) -> Result<(), String> {
        if tokens.len() > self.max_seq_len {
            return Err("restored Qwen4 prefix exceeds max_seq_len".into());
        }
        self.backend.restored(tokens.len())?;
        self.prefix = tokens;
        self.resident_lora_fp = self.active_lora_fingerprint();
        self.pending.clear();
        self.committed = Logits::device(self.backend.committed_logits().unwrap_or(0), 1);
        self.rows = Logits::default();
        self.rows_committed = false;
        Ok(())
    }

    pub fn load_reference(
        dir: &Path,
        ctx: CudaContext,
        max_seq_len: usize,
        tap_layers: Vec<usize>,
        tap_mode: Qwen4TapMode,
        experts: ExpertMode,
    ) -> Result<Self, String> {
        let config = Qwen4Config::from_dir(dir)?;
        let backend = ReferenceBackend::load(dir, &config, ctx, experts)?;
        Self::from_backend(config, Box::new(backend), max_seq_len, tap_layers, tap_mode)
    }

    pub fn load_reference_on_device(
        dir: &Path,
        ordinal: i32,
        max_seq_len: usize,
        tap_layers: Vec<usize>,
        tap_mode: Qwen4TapMode,
        experts: ExpertMode,
    ) -> Result<Self, String> {
        let device = CudaDevice::get(ordinal).map_err(cuda_err)?;
        let ctx = CudaContext::primary(&device).map_err(cuda_err)?;
        Self::load_reference(dir, ctx, max_seq_len, tap_layers, tap_mode, experts)
    }

    pub fn config(&self) -> &Qwen4Config {
        &self.config
    }
    pub fn tap_layer_ids(&self) -> &[usize] {
        &self.tap_layers
    }
    pub fn taps_ptr(&self) -> u64 {
        self.taps.as_device_ptr()
    }
    pub fn qsa_max_attended(&self) -> usize {
        self.max_attended
    }

    /// Loads one or more PEFT LoRA adapters onto the engine (or merges a single dense adapter at load).
    ///
    /// Dynamic mode (`merge_static == false`) uploads every adapter, recaptures the CUDA
    /// graphs once with the LoRA side branches, and leaves the **base** model active: call
    /// [`Self::select_lora`] per request. `merge_static` fuses exactly one adapter into the
    /// dense weights (BF16 or `--fp8-dense` E4M3 + scales) and makes it permanent.
    pub fn load_lora_adapters(
        &mut self,
        specs: &[crate::lora::LoraAdapterSpec],
        merge_static: bool,
    ) -> Result<Vec<crate::lora::LoraAdapterInfo>, String> {
        let infos = self.backend.load_lora(specs, merge_static)?;
        if merge_static && !specs.is_empty() {
            // the committed state was computed with the unmerged weights
            self.reset_caches()?;
            self.resident_lora_fp = self.active_lora_fingerprint();
        }
        Ok(infos)
    }

    /// Activates a loaded LoRA adapter by name, or `None` for the unadapted base model (`< 3 µs`).
    /// Never recaptures CUDA graphs; switching does not touch the committed state (prefix
    /// reuse is refused until the sequence is reset under the new adapter).
    pub fn select_lora(
        &mut self,
        name: Option<&str>,
    ) -> Result<crate::lora::AdapterFingerprint, String> {
        self.backend.select_lora(name)
    }

    pub fn active_lora_fingerprint(&self) -> crate::lora::AdapterFingerprint {
        if let Some(fp) = self.lora_switch.as_ref().and_then(|s| s.pending_fp()) {
            return fp;
        }
        self.backend
            .lora_bank()
            .map_or(crate::lora::BASE_ADAPTER_FP, |b| b.active_fingerprint())
    }

    pub fn loaded_loras(&self) -> &[crate::lora::LoraAdapterInfo] {
        self.backend.lora_bank().map_or(&[], |b| b.infos())
    }

    /// CUDA graphs the backend has captured so far.
    pub fn cuda_graph_captures(&self) -> usize {
        self.backend.graph_captures()
    }

    /// Constructs `lanes` (`1..=8`) paged CUDA Qwen4 serving lanes sharing a single
    /// resident `Qwen4Weights` allocation and a shared `Qwen4PagedKvPool`, with independent
    /// per-lane `select_lora` indirection and optional `DFlash2` drafters.
    #[allow(clippy::too_many_arguments)]
    pub fn load_paged_cuda_lanes(
        dir: &Path,
        device_ordinal: i32,
        lanes: usize,
        max_seq_len: usize,
        fp8_dense: bool,
        experts: ExpertMode,
        drafter_dir: Option<&Path>,
        shortlist: Option<&crate::DraftShortlist>,
        lora_specs: &[crate::lora::LoraAdapterSpec],
        lora_merge: bool,
        guard: &MemoryGuard,
    ) -> Result<Vec<Box<dyn crate::qwen4_batch::Qwen4ServingLane>>, String> {
        Self::load_paged_cuda_lanes_in_mode(
            dir, device_ordinal, lanes, max_seq_len, fp8_dense, experts, drafter_dir,
            shortlist, lora_specs, lora_merge, guard, crate::ExecMode::Exact,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn load_paged_cuda_lanes_in_mode(
        dir: &Path,
        device_ordinal: i32,
        lanes: usize,
        max_seq_len: usize,
        fp8_dense: bool,
        experts: ExpertMode,
        drafter_dir: Option<&Path>,
        shortlist: Option<&crate::DraftShortlist>,
        lora_specs: &[crate::lora::LoraAdapterSpec],
        lora_merge: bool,
        guard: &MemoryGuard,
        mode: crate::ExecMode,
    ) -> Result<Vec<Box<dyn crate::qwen4_batch::Qwen4ServingLane>>, String> {
        Self::load_paged_lanes_for_cache(
            dir,
            device_ordinal,
            lanes,
            max_seq_len,
            fp8_dense,
            experts,
            drafter_dir,
            shortlist,
            lora_specs,
            lora_merge,
            guard,
            mode,
            false,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn load_paged_lanes_for_cache(
        dir: &Path,
        device_ordinal: i32,
        lanes: usize,
        max_seq_len: usize,
        fp8_dense: bool,
        experts: ExpertMode,
        drafter_dir: Option<&Path>,
        shortlist: Option<&crate::DraftShortlist>,
        lora_specs: &[crate::lora::LoraAdapterSpec],
        lora_merge: bool,
        guard: &MemoryGuard,
        mode: crate::ExecMode,
        v2: bool,
    ) -> Result<Vec<Box<dyn crate::qwen4_batch::Qwen4ServingLane>>, String> {
        use crate::qwen4_batch::{
            validate_paged_lanes, Qwen4PagedKvPool, Qwen4PagedLane, Qwen4SpecLane,
        };
        let rows = configured_prefill_rows_from_env()?;
        validate_paged_lanes(lanes)?;
        let device = CudaDevice::get(device_ordinal).map_err(cuda_err)?;
        let ctx = CudaContext::primary(&device).map_err(cuda_err)?;
        let weights = CudaQwen4Backend::load_weights(dir, &ctx, fp8_dense, guard)?;
        let cfg = weights.config.clone();
        let (tap_layers, drafter_cfg) = match drafter_dir {
            Some(d) => {
                let c = crate::DFlash2Config::from_dir(d)?;
                (c.target_layer_ids.clone(), Some(c))
            }
            None => (Vec::new(), None),
        };
        // one physical KV page pool for every lane (sized so no lane can exhaust it)
        let page_size = if !v2 && max_seq_len >= 4096 {
            256
        } else {
            crate::qwen4_v2::QWEN4_V2_PAGE_TOKENS
        };
        let reserve = Qwen4Startup {
            drafter: drafter_dir.zip(drafter_cfg.as_ref()),
            shortlist,
            lora: lora_specs,
            merge: lora_merge,
        }.reservations(&cfg, max_seq_len, fp8_dense, tap_layers.len(), Some(page_size))?;
        let plan = CudaQwen4Backend::plan_prefill(
            &weights, max_seq_len, experts, guard, true, rows, lanes, reserve,
        )?;
        let qsa_layers = cfg.full_attention_layers().len();
        let pages = lanes * max_seq_len.div_ceil(page_size);
        ctx.set_current().map_err(cuda_err)?;
        let policy = VmmBudgetPolicy::from_guard_config(guard.config(), plan.fixed_resident_bytes());
        let budget = VmmBudgetTracker::new(policy).map_err(|e| e.to_string())?;
        let pool = Arc::new(Mutex::new(Qwen4PagedKvPool::new_with_budget(
            qsa_layers,
            pages,
            page_size,
            lanes,
            max_seq_len,
            Arc::new(budget),
        )?));
        let mut out: Vec<Box<dyn crate::qwen4_batch::Qwen4ServingLane>> = Vec::with_capacity(lanes);
        let mut shared_draft = None;
        for slot in 0..lanes {
            let lane_ctx = CudaContext::primary(&device).map_err(cuda_err)?;
            let mut backend =
                CudaQwen4Backend::from_plan(Arc::clone(&weights), lane_ctx, guard, &plan)?;
            if !lora_specs.is_empty() {
                crate::startup::step(crate::startup::Step::Adapters);
            }
            // a static merge rewrites the shared weights once (lane 0)
            let infos = if lora_specs.is_empty() {
                Vec::new()
            } else if lora_merge && slot > 0 {
                backend.load_lora_premerged(lora_specs)?
            } else {
                backend.load_lora(lora_specs, lora_merge)?
            };
            backend.set_exec_mode(mode)?;
            backend.set_cuda_graphs(true);
            let mut engine = Self::from_backend(
                cfg.clone(),
                Box::new(backend),
                max_seq_len,
                tap_layers.clone(),
                Qwen4TapMode::default(),
            )?;
            let switch = Arc::new(LoraSwitch::new(&infos, lora_merge));
            engine.lora_switch = Some(Arc::clone(&switch));
            if lora_merge {
                engine.resident_lora_fp = engine.active_lora_fingerprint();
            }
            if let Some(stats) = engine.prefill_pass_stats() {
                crate::startup::report(crate::startup::Event::Prefill(stats.active_prefill_rows));
            }
            if drafter_dir.is_some() {
                crate::startup::step(crate::startup::Step::Dflash);
            }
            let drafter = match drafter_dir {
                Some(d) => Some(DFlash2Engine::load_for_lane(d, &engine, guard, max_seq_len, &mut shared_draft)?),
                None => None,
            };
            let mut spec = Qwen4SpecLane::new(engine, drafter, shortlist)?;
            crate::startup::step(crate::startup::Step::Graphs);
            let (accept, verify) = match (&mut spec.drafter, &drafter_cfg) {
                (Some(d), Some(c)) => {
                    let max_k = c.block_size.saturating_sub(1).max(1);
                    d.prewarm_draft_graphs(&spec.engine, 1..=max_k)?;
                    let accept = (1..=max_k + 1).map(|m| (m, false)).collect();
                    let verify = (1..=max_k + 1).collect();
                    (accept, verify)
                }
                _ => (Vec::new(), vec![1]),
            };
            // target graphs read the lane's state: captured once it is bound
            spec.engine.paged_prewarm = Some((accept, verify));
            let lane = Qwen4PagedLane::new(spec, &cfg, Arc::clone(&pool), slot)?;
            out.push(Box::new(CudaPagedQwen4Lane {
                lane: Some(lane),
                lora: Some(switch),
                _weights: Some(Arc::clone(&weights)),
                _ctx: Some(CudaContext::primary(&device).map_err(cuda_err)?),
            }));
        }
        Ok(out)
    }

    /// Records that tokens are about to be committed under the active adapter.
    fn track_lora_commit(&mut self) {
        let active = self.active_lora_fingerprint();
        if self.prefix.is_empty() {
            self.resident_lora_fp = active;
        } else if self.resident_lora_fp != active {
            self.resident_lora_fp = LORA_MIXED_FP;
        }
    }

    /// Full logits of the last forward block, in token order (device backends keep every
    /// prefill row only with [`Self::set_full_prefill_logits`]).
    pub fn logits_rows(&self) -> &[f32] {
        self.try_logits_rows().unwrap_or(&[])
    }

    pub fn try_logits_rows(&self) -> Result<&[f32], String> {
        let v = self.config.vocab_size;
        let ctx = self.backend.ctx();
        let stream = self.backend.stream();
        if !self.pending.is_empty() || self.rows_committed {
            self.rows.get(v, ctx, stream)
        } else {
            self.committed.get(v, ctx, stream)
        }
    }

    fn logits_result(&self) -> Result<&[f32], String> {
        let v = self.config.vocab_size;
        let ctx = self.backend.ctx();
        let stream = self.backend.stream();
        if self.pending.is_empty() {
            self.committed.get(v, ctx, stream)
        } else {
            self.rows.get(v, ctx, stream)
        }
    }

    fn check_input(&self, tokens: &[u32]) -> Result<(), String> {
        if tokens.is_empty()
            || tokens
                .iter()
                .any(|&token| token as usize >= self.config.vocab_size)
        {
            return Err("empty or out-of-range Qwen4 input".into());
        }
        remaining_capacity(self.max_seq_len, self.prefix.len(), tokens.len())?;
        Ok(())
    }

    fn run(&mut self, tokens: &[u32], verify: bool) -> Result<Vec<f32>, String> {
        self.check_input(tokens)?;
        self.backend.ctx().set_current().map_err(cuda_err)?;
        let result = self
            .backend
            .forward(tokens, &self.tap_layers, self.tap_mode, verify)?;
        let expected_logits = checked_logits_len(tokens.len(), self.config.vocab_size)?;
        let expected_taps = tokens
            .len()
            .checked_mul(self.tap_layers.len())
            .and_then(|n| n.checked_mul(self.config.hidden_size))
            .ok_or_else(|| "Qwen4 tap dimensions overflow".to_string())?;
        if result.logits.len() != expected_logits || result.taps.len() != expected_taps {
            return Err("Qwen4 backend returned invalid logits or tap dimensions".into());
        }
        if !result.taps.is_empty() {
            self.taps
                .copy_from_host(bytes(&result.taps), self.backend.stream())
                .map_err(cuda_err)?;
            self.backend.stream().synchronize().map_err(cuda_err)?;
        }
        self.max_attended = self.max_attended.max(result.qsa_max_attended);
        Ok(result.logits)
    }

    fn run_device(
        &mut self,
        tokens: &[u32],
        kind: Qwen4StepKind,
    ) -> Result<Qwen4DeviceStep, String> {
        self.check_input(tokens)?;
        self.backend.ctx().set_current().map_err(cuda_err)?;
        self.sync_lora()?;
        let taps = self.taps.as_device_ptr();
        let step =
            self.backend
                .forward_device(tokens, &self.tap_layers, self.tap_mode, kind, taps)?;
        self.max_attended = self.max_attended.max(step.qsa_max_attended);
        Ok(step)
    }

    /// Applies a pending serving-lane adapter request.
    fn sync_lora(&mut self) -> Result<(), String> {
        if let Some(name) = self.lora_switch.as_ref().and_then(|s| s.take()) {
            self.backend.select_lora(name.as_deref())?;
        }
        Ok(())
    }

    fn committed_from_device(&mut self) {
        self.committed = Logits::device(self.backend.committed_logits().unwrap_or(0), 1);
    }
}

impl BareModelEngine for Qwen4Engine {
    fn model_type(&self) -> &'static str {
        "qwen4_moe"
    }
    fn eos_token_id(&self) -> u32 {
        self.config.eos_token_ids[0]
    }
    fn vocab_size(&self) -> usize {
        self.config.vocab_size
    }
    fn max_seq_len(&self) -> usize {
        self.max_seq_len
    }
    fn pos(&self) -> usize {
        self.prefix.len()
    }

    fn reset_caches(&mut self) -> Result<(), String> {
        self.backend.reset()?;
        self.prefix.clear();
        self.committed = Logits::default();
        self.rows = Logits::default();
        self.rows_committed = false;
        self.pending.clear();
        self.max_attended = 0;
        Ok(())
    }

    fn prefix_reuse_len(&self, prompt: &[u32]) -> usize {
        // never reuse KV / DeltaNet state computed under another LoRA adapter
        if self.active_lora_fingerprint() != self.resident_lora_fp {
            return 0;
        }
        if prompt.starts_with(&self.prefix) && prompt.len() > self.prefix.len() {
            self.prefix.len()
        } else {
            0
        }
    }

    fn prefill(&mut self, tokens: &[u32]) -> Result<u32, String> {
        self.prefill_with_taps(tokens, &mut |_, _, _, _| Ok(()))
    }

    fn decode_step(&mut self, token: u32) -> Result<u32, String> {
        if !self.device {
            return self.prefill_impl(&[token], &mut |_, _, _, _| Ok(()), false);
        }
        self.pending.clear();
        let step = self.run_device(&[token], Qwen4StepKind::Decode)?;
        self.track_lora_commit();
        self.prefix.push(token);
        self.committed_from_device();
        self.rows = Logits::default();
        self.rows_committed = false;
        first_argmax(&step.argmax, self.config.vocab_size)
    }

    fn logits(&self) -> &[f32] {
        self.logits_result().unwrap_or(&[])
    }

    fn sync_logits(&mut self) -> Result<(), String> {
        self.logits_result().map(|_| ())
    }
}

impl Qwen4SpecTarget for Qwen4Engine {
    fn verify_survivors(&mut self, cut: SurvivorCut) -> Result<Option<SurvivorRows>, String> {
        if self.pending.is_empty() {
            return Err("Qwen4 survivors need a verified block".into());
        }
        self.backend.verify_survivors(cut)
    }
}

impl SpecTargetEngine for Qwen4Engine {
    fn eos_token_ids(&self) -> &[u32] {
        &self.config.eos_token_ids
    }
    fn hidden_size(&self) -> usize {
        self.config.hidden_size
    }
    fn num_tap_layers(&self) -> usize {
        self.tap_layers.len()
    }
    fn target_head(&self) -> SpecTargetHead<'_> {
        SpecTargetHead::new(
            self.backend.ctx(),
            self.backend.stream(),
            self.backend.unembed_ptr(),
            self.backend.fp8_unembed(),
            self.backend.fp8_kernels(),
        )
    }
    fn ctx(&self) -> &CudaContext {
        self.backend.ctx()
    }
    fn stream(&self) -> &CudaStream {
        self.backend.stream()
    }
    fn common_kernels(&self) -> &InklingKernels {
        self.backend.common_kernels()
    }
    fn fp8_kernels(&self) -> Option<&Fp8DenseKernels> {
        self.backend.fp8_kernels()
    }
    fn embed_ptr(&self) -> u64 {
        self.backend.embed_ptr()
    }
    fn embed_norm_ptr(&self) -> Option<(u64, f32)> {
        None
    }
    fn unembed_ptr(&self) -> u64 {
        self.backend.unembed_ptr()
    }
    fn fp8_unembed(&self) -> Option<(u64, u64)> {
        self.backend.fp8_unembed()
    }

    fn prewarm_verify_graphs(&mut self, ms: &[usize]) -> Result<(), String> {
        if ms.iter().any(|m| !(1..=MAX_VERIFY_B).contains(m)) {
            return Err("Qwen4 verify batch must be in 1..=8".into());
        }
        self.backend.ctx().set_current().map_err(cuda_err)?;
        self.backend
            .configure_taps(self.taps.as_device_ptr(), &self.tap_layers, self.tap_mode);
        self.backend.prewarm_verify(ms)
    }

    fn prewarm_accept_graphs(&mut self, ms: &[(usize, bool)]) -> Result<(), String> {
        if ms.iter().any(|(m, _)| !(1..=MAX_VERIFY_B).contains(m)) {
            return Err("Qwen4 verify batch must be in 1..=8".into());
        }
        self.backend.ctx().set_current().map_err(cuda_err)?;
        self.backend
            .configure_taps(self.taps.as_device_ptr(), &self.tap_layers, self.tap_mode);
        self.backend.prewarm_accept(ms)
    }

    fn verify_block_argmax(&mut self, tokens: &[u32]) -> Result<(Vec<u32>, u64), String> {
        if !(1..=MAX_VERIFY_B).contains(&tokens.len()) {
            return Err("Qwen4 verify batch must be in 1..=8".into());
        }
        self.pending.clear();
        let argmax = if self.device {
            let step = self.run_device(tokens, Qwen4StepKind::Verify)?;
            self.rows = Logits::device(step.logits, step.logit_rows);
            step.argmax
        } else {
            let logits = self.run(tokens, true)?;
            let argmax = logits
                .chunks_exact(self.config.vocab_size)
                .map(|row| argmax_f32(row) as u32)
                .collect();
            self.rows = Logits::host(logits);
            argmax
        };
        self.rows_committed = false;
        self.pending.extend_from_slice(tokens);
        Ok((argmax, self.taps_ptr()))
    }

    fn commit_verified(&mut self, count: usize) -> Result<(), String> {
        if count > self.pending.len() {
            return Err("Qwen4 commit exceeds the verified prefix".into());
        }
        self.backend.commit(count)?;
        if count > 0 {
            if self.device {
                self.committed_from_device();
            } else {
                let width = self.config.vocab_size;
                let rows = self.rows.get(width, self.backend.ctx(), self.backend.stream())?;
                let row_start = (count - 1)
                    .checked_mul(width)
                    .ok_or_else(|| "Qwen4 logits row offset overflow".to_string())?;
                let row_end = row_start
                    .checked_add(width)
                    .ok_or_else(|| "Qwen4 logits row length overflow".to_string())?;
                let row = rows
                    .get(row_start..row_end)
                    .filter(|row| row.len() == width)
                    .ok_or_else(|| "Qwen4 backend returned an invalid committed logits row".to_string())?;
                self.committed = Logits::host(row.to_vec());
            }
            self.track_lora_commit();
            self.prefix.extend_from_slice(&self.pending[..count]);
        }
        self.pending.clear();
        self.rows = Logits::default();
        Ok(())
    }

    fn verify_accept_commit(
        &mut self,
        tokens: &[u32],
        parents: Option<&[i32]>,
        budget: usize,
    ) -> Result<AcceptOutcome, String> {
        if budget == 0 {
            return Ok(AcceptOutcome {
                path: Vec::new(),
                emitted: Vec::new(),
                hit_stop: true,
                taps: self.taps_ptr(),
            });
        }
        if let Some(parents) = parents {
            return self.verify_tree(tokens, parents, budget);
        }
        if self.device {
            if !(1..=MAX_VERIFY_B).contains(&tokens.len()) {
                return Err("Qwen4 verify batch must be in 1..=8".into());
            }
            self.pending.clear();
            let step = self.run_device(tokens, Qwen4StepKind::VerifyAccept { budget })?;
            let emitted = step.argmax;
            let last = *emitted
                .last()
                .ok_or("Qwen4 device acceptance emitted nothing")?;
            let hit_stop = self.eos_token_ids().contains(&last) || emitted.len() == budget;
            self.track_lora_commit();
            self.prefix.extend_from_slice(&tokens[..emitted.len()]);
            self.committed_from_device();
            self.rows = Logits::default();
            self.rows_committed = false;
            return Ok(AcceptOutcome {
                path: (0..emitted.len()).collect(),
                emitted,
                hit_stop,
                taps: self.taps_ptr(),
            });
        }
        let (top, taps) = self.verify_block_argmax(tokens)?;
        let mut emitted = Vec::new();
        let mut hit_stop = false;
        for (index, token) in top.into_iter().enumerate() {
            emitted.push(token);
            hit_stop = self.eos_token_ids().contains(&token) || emitted.len() == budget;
            if hit_stop || tokens.get(index + 1) != Some(&token) {
                break;
            }
        }
        self.commit_verified(emitted.len())?;
        Ok(AcceptOutcome {
            path: (0..emitted.len()).collect(),
            emitted,
            hit_stop,
            taps,
        })
    }

    fn prefill_with_taps(&mut self, tokens: &[u32], sink: &mut TapSink<'_>) -> Result<u32, String> {
        self.prefill_impl(tokens, sink, true)
    }

    fn decode_with_taps(&mut self, token: u32, sink: &mut TapSink<'_>) -> Result<u32, String> {
        self.prefill_impl(&[token], sink, false)
    }
}

impl Qwen4Engine {
    pub fn set_prefill_counter(&mut self, counter: Arc<AtomicU64>) {
        self.prefill_counter = Some(counter);
    }

    fn prefill_impl(
        &mut self,
        tokens: &[u32],
        sink: &mut TapSink<'_>,
        count_prefill: bool,
    ) -> Result<u32, String> {
        if tokens.is_empty()
            || tokens
                .iter()
                .any(|&token| token as usize >= self.config.vocab_size)
        {
            return Err("empty or out-of-range Qwen4 prefill".into());
        }
        remaining_capacity(self.max_seq_len, self.pos(), tokens.len())?;
        self.pending.clear();
        let mut next = 0;
        for chunk in tokens.chunks(QWEN4_MAX_PREFILL_B) {
            let base = self.pos();
            if self.device {
                let kind = if chunk.len() == 1 {
                    Qwen4StepKind::Decode
                } else {
                    Qwen4StepKind::Prefill {
                        full_logits: self.full_prefill_logits,
                    }
                };
                let step = self.run_device(chunk, kind)?;
                next = first_argmax(&step.argmax, self.config.vocab_size)?;
                self.committed_from_device();
                self.rows_committed = step.logit_rows > 1;
                self.rows = if self.rows_committed {
                    Logits::device(step.logits, step.logit_rows)
                } else {
                    Logits::default()
                };
            } else {
                let logits = self.run(chunk, false)?;
                let width = self.config.vocab_size;
                let row_start = logits
                    .len()
                    .checked_sub(width)
                    .ok_or_else(|| "Qwen4 backend returned a short logits row".to_string())?;
                let row = logits
                    .get(row_start..)
                    .filter(|row| row.len() == width)
                    .ok_or_else(|| "Qwen4 backend returned an invalid logits row".to_string())?;
                next = argmax_f32(row) as u32;
                let committed = row.to_vec();
                self.committed = Logits::host(committed);
                self.rows = Logits::host(logits);
                self.rows_committed = true;
            }
            self.track_lora_commit();
            self.prefix.extend_from_slice(chunk);
            if let Some(counter) = self.prefill_counter.as_ref().filter(|_| count_prefill) {
                counter.fetch_add(chunk.len() as u64, Ordering::Relaxed);
            }
            sink(self, base, self.taps_ptr(), chunk.len())?;
        }
        Ok(next)
    }

    /// Evaluate a parent-before-child tree without committing any node. On CUDA
    /// (when `pos + n <= max_seq_len`), evaluates the entire tree in one single
    /// forward pass; otherwise falls back to one causal verify block per leaf.
    /// The visitor sees each node once and can inspect logits and taps at the
    /// supplied row before scratch is reused.
    pub fn verify_tree_nodes(
        &mut self,
        tokens: &[u32],
        parents: &[i32],
        mut visit: impl FnMut(&Self, usize, usize),
    ) -> Result<Vec<u32>, String> {
        let n = tokens.len();
        if !(1..=MAX_VERIFY_B).contains(&n) || parents.len() != n || parents[0] != -1
            || parents.iter().enumerate().skip(1).any(|(i, &p)| p < 0 || p as usize >= i)
            || tokens.iter().any(|&t| t as usize >= self.vocab_size())
            || !self.pending.is_empty()
        {
            return Err("invalid Qwen4 verification tree or pending block".into());
        }
        if self.device
            && self
                .max_seq_len
                .checked_sub(self.pos())
                .is_some_and(|remaining| n <= remaining)
        {
            let mut par = [-1i32; MAX_VERIFY_B];
            par[..n].copy_from_slice(parents);
            let step = self.run_device(tokens, Qwen4StepKind::VerifyTree { parents: par })?;
            self.rows = Logits::device(step.logits, step.logit_rows);
            self.rows_committed = false;
            self.pending.extend_from_slice(tokens);
            for i in 0..n {
                visit(self, i, i);
            }
            self.commit_verified(0)?;
            return Ok(step.argmax);
        }
        let mut tops = vec![0; n];
        let mut seen = [false; MAX_VERIFY_B];
        let mut path = Vec::with_capacity(n);
        let mut chain = Vec::with_capacity(n);
        for leaf in 0..n {
            if parents.contains(&(leaf as i32)) {
                continue;
            }
            path.clear();
            let mut node = leaf as i32;
            while node >= 0 {
                path.push(node as usize);
                node = parents[node as usize];
            }
            path.reverse();
            remaining_capacity(self.max_seq_len, self.pos(), path.len())?;
            chain.clear();
            chain.extend(path.iter().map(|&i| tokens[i]));
            let (ids, _) = self.verify_block_argmax(&chain)?;
            for (row, &i) in path.iter().enumerate() {
                if !seen[i] {
                    visit(self, i, row);
                    tops[i] = ids[row];
                    seen[i] = true;
                }
            }
            self.commit_verified(0)?;
        }
        Ok(tops)
    }

    fn verify_tree(
        &mut self,
        tokens: &[u32],
        parents: &[i32],
        budget: usize,
    ) -> Result<AcceptOutcome, String> {
        let n = tokens.len();
        if !(1..=MAX_VERIFY_B).contains(&n)
            || parents.len() != n
            || parents[0] != -1
            || parents
                .iter()
                .enumerate()
                .skip(1)
                .any(|(i, &p)| p < 0 || p as usize >= i)
            || tokens.iter().any(|&t| t as usize >= self.vocab_size())
            || !self.pending.is_empty()
        {
            return Err("invalid Qwen4 verification tree or pending block".into());
        }
        if self.device
            && self
                .max_seq_len
                .checked_sub(self.pos())
                .is_some_and(|remaining| n <= remaining)
        {
            let mut par = [-1i32; MAX_VERIFY_B];
            par[..n].copy_from_slice(parents);
            let step =
                self.run_device(tokens, Qwen4StepKind::VerifyAcceptTree { parents: par, budget })?;
            let emitted = step.argmax;
            let path = step.path;
            let last = *emitted
                .last()
                .ok_or("Qwen4 device tree acceptance emitted nothing")?;
            let hit_stop = self.eos_token_ids().contains(&last) || emitted.len() == budget;
            self.track_lora_commit();
            for &idx in &path {
                self.prefix.push(tokens[idx]);
            }
            self.committed_from_device();
            self.rows = Logits::default();
            self.rows_committed = false;
            return Ok(AcceptOutcome {
                path,
                emitted,
                hit_stop,
                taps: self.taps_ptr(),
            });
        }
        let tops = self.verify_tree_nodes(tokens, parents, |_, _, _| {})?;
        let mut path = vec![0];
        let mut emitted = Vec::new();
        let hit_stop = loop {
            let node = *path.last().unwrap();
            let token = tops[node];
            emitted.push(token);
            if self.eos_token_ids().contains(&token) || emitted.len() == budget {
                break true;
            }
            let Some(child) = (node + 1..tokens.len())
                .find(|&i| parents[i] == node as i32 && tokens[i] == token)
            else {
                break false;
            };
            path.push(child);
        };
        // Replay only the accepted path to compact KV, taps and recurrent state.
        let chain: Vec<_> = path.iter().map(|&i| tokens[i]).collect();
        let (_, taps) = self.verify_block_argmax(&chain)?;
        self.commit_verified(path.len())?;
        Ok(AcceptOutcome { path, emitted, hit_stop, taps })
    }
}

fn cuda_err(error: bare_cuda::CudaError) -> String {
    error.to_string()
}

fn bytes<T: Pod>(input: &[T]) -> &[u8] {
    // SAFETY: Pod restricts callers to initialized, padding-free scalars.
    unsafe { std::slice::from_raw_parts(input.as_ptr().cast(), std::mem::size_of_val(input)) }
}

trait Pod: Copy {}
impl Pod for u16 {}
impl Pod for f32 {}

fn bf_bits(value: f32) -> u16 {
    let bits = value.to_bits();
    (bits.wrapping_add(0x7fff + ((bits >> 16) & 1)) >> 16) as u16
}
fn fp(bits: u16) -> f32 {
    f32::from_bits(u32::from(bits) << 16)
}
fn bf(value: f32) -> f32 {
    fp(bf_bits(value))
}
fn sigmoid(value: f32) -> f32 {
    1.0 / (1.0 + (-value).exp())
}
fn silu(value: f32) -> f32 {
    value * sigmoid(value)
}
fn dot(left: &[f32], right: &[f32]) -> f32 {
    left.iter()
        .zip(right)
        .map(|(&a, &b)| f64::from(a) * f64::from(b))
        .sum::<f64>() as f32
}
fn softmax(values: &mut [f32]) {
    let max = values.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut sum = 0.0;
    for v in values.iter_mut() {
        *v = (*v - max).exp();
        sum += *v;
    }
    for v in values {
        *v /= sum;
    }
}

fn fp8(byte: u8) -> f32 {
    let exponent = (byte >> 3) & 15;
    let mantissa = f32::from(byte & 7);
    let magnitude = if exponent == 0 {
        mantissa / 512.0
    } else {
        (1.0 + mantissa / 8.0) * 2.0f32.powi(i32::from(exponent) - 7)
    };
    if byte & 128 == 0 {
        magnitude
    } else {
        -magnitude
    }
}

fn upload(bytes: &[u8], stream: &CudaStream) -> Result<DeviceBuffer, String> {
    let mut buffer = DeviceBuffer::alloc(bytes.len()).map_err(cuda_err)?;
    buffer.copy_from_host(bytes, stream).map_err(cuda_err)?;
    stream.synchronize().map_err(cuda_err)?;
    Ok(buffer)
}

fn tensor_floats(view: TensorView<'_>) -> Result<Vec<f32>, String> {
    view.expect_dtype(DType::BF16)?;
    Ok(view
        .data
        .as_chunks::<2>()
        .0
        .iter()
        .map(|&pair| fp(u16::from_le_bytes(pair)))
        .collect())
}

struct Matrix {
    buffer: DeviceBuffer,
    lo: Option<DeviceBuffer>,
    row_scales: Option<Vec<f32>>,
    n: usize,
    k: usize,
}

impl Matrix {
    fn from_tensor(view: TensorView<'_>, stream: &CudaStream) -> Result<Self, String> {
        view.expect_dtype(DType::BF16)?;
        let &[n, k] = view.meta.shape.as_slice() else {
            return Err(format!("{} is not a matrix", view.meta.name));
        };
        Ok(Self {
            buffer: upload(view.data, stream)?,
            lo: None,
            row_scales: None,
            n,
            k,
        })
    }

    fn dequantized(
        data: &[f32],
        n: usize,
        k: usize,
        mode: ExpertMode,
        stream: &CudaStream,
    ) -> Result<Self, String> {
        let hi: Vec<_> = data.iter().map(|&v| bf_bits(v)).collect();
        let lo = if mode == ExpertMode::W4A4 {
            let lo: Vec<_> = data
                .iter()
                .zip(&hi)
                .map(|(&v, &high)| bf_bits(v - fp(high)))
                .collect();
            Some(upload(bytes(&lo), stream)?)
        } else {
            None
        };
        Ok(Self {
            buffer: upload(bytes(&hi), stream)?,
            lo,
            row_scales: None,
            n,
            k,
        })
    }
}

struct Math {
    x: Option<DeviceBuffer>,
    y: Option<DeviceBuffer>,
    kernels: InklingKernels,
    stream: CudaStream,
}

impl Math {
    fn scratch(buffer: &mut Option<DeviceBuffer>, len: usize) -> Result<&mut DeviceBuffer, String> {
        if buffer.as_ref().is_none_or(|b| b.len_bytes() < len) {
            *buffer = Some(DeviceBuffer::alloc_managed(len).map_err(cuda_err)?);
        }
        Ok(buffer.as_mut().expect("scratch allocated"))
    }

    fn matmul(
        &mut self,
        matrix: &Matrix,
        x: &[f32],
        activation: Option<f32>,
    ) -> Result<Vec<f32>, String> {
        let m = x.len() / matrix.k;
        if m == 0 || !x.len().is_multiple_of(matrix.k) {
            return Err("invalid Qwen4 matrix multiplication input shape".into());
        }
        let count = m * matrix.n;
        let input = Self::scratch(&mut self.x, x.len() * 2)?;
        let output = Self::scratch(&mut self.y, count * 4)?;
        let mut result = vec![0.0; count];

        if let (Some(lo_w), Some(scale)) = (&matrix.lo, activation) {
            let quantized = fake_quant(x, scale);
            // Split f32 into two BF16 terms. Four additive BF16 products retain
            // the f32 dequantized values before rounding the projected output.
            let hi: Vec<_> = quantized.iter().map(|&v| bf_bits(v)).collect();
            let lo: Vec<_> = quantized
                .iter()
                .zip(&hi)
                .map(|(&v, &high)| bf_bits(v - fp(high)))
                .collect();
            for part in [&hi, &lo] {
                // SAFETY: managed scratch is synchronized before CPU access.
                unsafe {
                    input.as_host_slice_mut::<u16>()[..x.len()].copy_from_slice(part);
                }
                for weights in [&matrix.buffer, lo_w] {
                    self.kernels
                        .linear_f32_batched(
                            &self.stream,
                            input.as_device_ptr(),
                            weights.as_device_ptr(),
                            m as i32,
                            matrix.k as i32,
                            matrix.n as i32,
                            output.as_device_ptr(),
                        )
                        .map_err(cuda_err)?;
                    self.stream.synchronize().map_err(cuda_err)?;
                    // SAFETY: the projection initialized the synchronized f32 scratch.
                    let values = unsafe { &output.as_host_slice::<f32>()[..count] };
                    for (result, &value) in result.iter_mut().zip(values) {
                        *result += value;
                    }
                }
            }
            for value in &mut result {
                *value = bf(*value);
            }
        } else {
            // SAFETY: managed scratch is synchronized before CPU access.
            let dest = unsafe { &mut input.as_host_slice_mut::<u16>()[..x.len()] };
            for (slot, &value) in dest.iter_mut().zip(x) {
                *slot = bf_bits(value);
            }
            if let Some(scales) = &matrix.row_scales {
                self.kernels
                    .linear_f32_batched(
                        &self.stream,
                        input.as_device_ptr(),
                        matrix.buffer.as_device_ptr(),
                        m as i32,
                        matrix.k as i32,
                        matrix.n as i32,
                        output.as_device_ptr(),
                    )
                    .map_err(cuda_err)?;
                self.stream.synchronize().map_err(cuda_err)?;
                // SAFETY: the projection initialized the synchronized f32 scratch.
                let values = unsafe { &output.as_host_slice::<f32>()[..count] };
                for (i, dst) in result.iter_mut().enumerate() {
                    *dst = bf(values[i] * scales[i % matrix.n]);
                }
                return Ok(result);
            }
            self.kernels
                .linear_bf16_batched(
                    &self.stream,
                    input.as_device_ptr(),
                    matrix.buffer.as_device_ptr(),
                    m as i32,
                    matrix.k as i32,
                    matrix.n as i32,
                    output.as_device_ptr(),
                )
                .map_err(cuda_err)?;
            self.stream.synchronize().map_err(cuda_err)?;
            // SAFETY: the projection initialized the synchronized BF16 scratch.
            let values = unsafe { &output.as_host_slice::<u16>()[..count] };
            for (dest, &value) in result.iter_mut().zip(values) {
                *dest = fp(value);
            }
        }
        Ok(result)
    }
}

const E2M1: [f32; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];

fn quant_nearest(magnitude: f32, codes: &[f32]) -> f32 {
    let hi = codes
        .partition_point(|&code| code < magnitude)
        .min(codes.len() - 1);
    if hi == 0 {
        return codes[0];
    }
    let lo = hi - 1;
    let d_lo = magnitude - codes[lo];
    let d_hi = codes[hi] - magnitude;
    if d_lo < d_hi || (d_lo == d_hi && lo.is_multiple_of(2)) {
        codes[lo]
    } else {
        codes[hi]
    }
}

fn fake_quant(input: &[f32], scale: f32) -> Vec<f32> {
    let table: [f32; 127] = std::array::from_fn(|i| fp8(i as u8));
    let mut output = Vec::with_capacity(input.len());
    for group in input.chunks(16) {
        let max = group.iter().map(|v| v.abs()).fold(0.0, f32::max);
        let denom = quant_nearest((max / (6.0 * scale)).min(448.0), &table) * scale;
        output.extend(group.iter().map(|&v| {
            if denom == 0.0 {
                0.0
            } else {
                quant_nearest((v / denom).abs().min(6.0), &E2M1).copysign(v) * denom
            }
        }));
    }
    output
}

struct Loader<'a> {
    archive: &'a ShardedSafetensors,
    stream: &'a CudaStream,
    prefix: String,
}

impl<'a> Loader<'a> {
    fn at(&self, suffix: &str) -> Self {
        Self {
            archive: self.archive,
            stream: self.stream,
            prefix: format!("{}{suffix}", self.prefix),
        }
    }

    fn tensor(&self, name: &str) -> Result<TensorView<'a>, String> {
        self.archive
            .get(&format!("{}{name}", self.prefix))
            .map(|(_, tensor)| tensor)
    }

    fn matrix(&self, name: &str) -> Result<Matrix, String> {
        let w = self.tensor(name)?;
        if w.meta.dtype != DType::F8E4M3 {
            return Matrix::from_tensor(w, self.stream);
        }
        let &[n, k] = w.meta.shape.as_slice() else {
            return Err(format!("{} is not a matrix", w.meta.name));
        };
        let scale = self.tensor(&format!("{name}_scale"))?;
        crate::qwen4_config::validate_row_scale(scale.meta, n)?;
        // The reference GEMM can represent each E4M3 code exactly in BF16.
        // Apply its row scale after the FP32 dot product, before BF16 rounding.
        let table: [u16; 256] = std::array::from_fn(|b| bf_bits(fp8(b as u8)));
        let codes: Vec<_> = w.data.iter().map(|&b| table[b as usize]).collect();
        let scales = scale
            .data
            .as_chunks::<4>()
            .0
            .iter()
            .copied()
            .map(f32::from_le_bytes)
            .collect();
        Ok(Matrix {
            buffer: upload(bytes(&codes), self.stream)?,
            lo: None,
            row_scales: Some(scales),
            n,
            k,
        })
    }

    fn weight(&self, name: &str) -> Result<Vec<f32>, String> {
        tensor_floats(self.tensor(name)?)
    }

    fn integers(&self, name: &str) -> Result<Vec<i64>, String> {
        let tensor = self.tensor(name)?;
        tensor.expect_dtype(DType::I64)?;
        Ok(tensor
            .data
            .as_chunks::<8>()
            .0
            .iter()
            .map(|&v| i64::from_le_bytes(v))
            .collect())
    }

    fn scalar(&self, name: &str) -> Result<f32, String> {
        let tensor = self.tensor(name)?;
        tensor.expect_dtype(DType::F32)?;
        let bytes = tensor
            .data
            .try_into()
            .map_err(|_| format!("{name} is not a scalar"))?;
        Ok(f32::from_le_bytes(bytes))
    }
}

struct Hyper {
    norm: Vec<f32>,
    down: Matrix,
    up: Matrix,
    inject: Option<Matrix>,
}

impl Hyper {
    fn load(loader: &Loader<'_>, inject: bool) -> Result<Self, String> {
        Ok(Self {
            norm: loader.weight("hc_norm.weight")?,
            down: loader.matrix("input_mix_weight_down.weight")?,
            up: loader.matrix("input_mix_weight_up.weight")?,
            inject: inject
                .then(|| loader.matrix("block_inject_weight.weight"))
                .transpose()?,
        })
    }

    fn mix(
        &self,
        math: &mut Math,
        config: &Qwen4Config,
        x: &[f32],
    ) -> Result<(Vec<f32>, Vec<f32>), String> {
        let h = config.hidden_size;
        let streams = config.hc_count;
        let width = h * streams;
        let normed = rms_1p(x, &self.norm, h, config.rms_norm_eps);
        let mut low = math.matmul(&self.down, &normed, None)?;
        for v in &mut low {
            *v = bf(silu(bf(*v / streams as f32)));
        }
        let mix = math.matmul(&self.up, &low, None)?;
        let mixed = normed
            .chunks_exact(width)
            .zip(mix.chunks_exact(width))
            .flat_map(|(x, mix)| {
                (0..h).map(move |j| {
                    let total: f32 = (0..streams)
                        .map(|s| {
                            let i = s * h + j;
                            bf(bf(sigmoid(mix[i])) * x[i])
                        })
                        .sum();
                    bf(total / streams as f32)
                })
            })
            .collect();
        Ok((mixed, normed))
    }

    fn combine(
        &self,
        math: &mut Math,
        config: &Qwen4Config,
        x: &mut [f32],
        normed: &[f32],
        y: &[f32],
    ) -> Result<(), String> {
        let inject = self
            .inject
            .as_ref()
            .ok_or("missing Qwen4 injection projection")?;
        let weights = math.matmul(inject, normed, None)?;
        let h = config.hidden_size;
        let streams = config.hc_count;
        for ((residual, output), weights) in x
            .chunks_exact_mut(h * streams)
            .zip(y.chunks_exact(h))
            .zip(weights.chunks_exact(streams))
        {
            for (stream, &weight) in residual.chunks_exact_mut(h).zip(weights) {
                let factor = 2.0 * bf(sigmoid(bf(weight / streams as f32)));
                for (slot, &v) in stream.iter_mut().zip(output) {
                    *slot = bf(*slot + bf(v * factor));
                }
            }
        }
        Ok(())
    }
}

fn rms_1p(input: &[f32], weights: &[f32], group: usize, eps: f32) -> Vec<f32> {
    let width = weights.len();
    let mut output = Vec::with_capacity(input.len());
    for (index, row) in input.chunks_exact(group).enumerate() {
        let start = index * group % width;
        let norm = (dot(row, row) / group as f32 + eps).sqrt().recip();
        output.extend(
            row.iter()
                .zip(&weights[start..start + group])
                .map(|(&v, &w)| bf(v * norm * (1.0 + w))),
        );
    }
    output
}

fn depth_conv(
    input: &[f32],
    history: &mut Vec<f32>,
    weights: &[f32],
    width: usize,
    dilation: usize,
) -> Vec<f32> {
    let k = weights.len() / width;
    let hist = history.len();
    history.extend_from_slice(input);
    let mut output = Vec::with_capacity(input.len());
    for time in 0..input.len() / width {
        for (j, filter) in weights.chunks_exact(k).enumerate() {
            let val: f32 = filter
                .iter()
                .enumerate()
                .map(|(bin, &coef)| history[(time + bin * dilation) * width + j] * coef)
                .sum();
            output.push(bf(silu(bf(val))));
        }
    }
    history.drain(..history.len() - hist);
    output
}

struct DeltaWeights {
    qkv: Matrix,
    z: Matrix,
    a: Matrix,
    b: Matrix,
    out: Matrix,
    conv: Vec<f32>,
    norm: Vec<f32>,
    a_log: Vec<f32>,
    bias: Vec<f32>,
}

impl DeltaWeights {
    fn load(l: &Loader<'_>) -> Result<Self, String> {
        Ok(Self {
            qkv: l.matrix("in_proj_qkv.weight")?,
            z: l.matrix("in_proj_z.weight")?,
            a: l.matrix("in_proj_a.weight")?,
            b: l.matrix("in_proj_b.weight")?,
            out: l.matrix("out_proj.weight")?,
            conv: l.weight("conv1d.weight")?,
            norm: l.weight("norm.weight")?,
            a_log: l.weight("A_log")?,
            bias: l.weight("dt_bias")?,
        })
    }
}

#[derive(Clone)]
struct DeltaState {
    conv: Vec<f32>,
    ssm: Vec<f32>,
    initialized: bool,
}

impl DeltaWeights {
    fn forward(
        &self,
        math: &mut Math,
        c: &Qwen4Config,
        x: &[f32],
        state: &mut DeltaState,
    ) -> Result<Vec<f32>, String> {
        let nk = c.linear_num_key_heads;
        let nv = c.linear_num_value_heads;
        let dk = c.linear_key_head_dim;
        let dv = c.linear_value_head_dim;
        let kd = nk * dk;
        let qkv = math.matmul(&self.qkv, x, None)?;
        let qkv = depth_conv(&qkv, &mut state.conv, &self.conv, 2 * kd + nv * dv, 1);
        let z = math.matmul(&self.z, x, None)?;
        let a = math.matmul(&self.a, x, None)?;
        let b = math.matmul(&self.b, x, None)?;
        let root_k = (dk as f32).sqrt();
        let rows = qkv.len() / (2 * kd + nv * dv);
        let mut normalized_q = vec![0.0; rows * nv * dk];
        let mut normalized_k = vec![0.0; rows * nv * dk];
        let mut values = vec![0.0; rows * nv * dv];
        let mut betas = vec![0.0; rows * nv];
        let mut growth = vec![0.0; rows * nv];
        for (row, qkv) in qkv.chunks_exact(2 * kd + nv * dv).enumerate() {
            for head in 0..nv {
                let start = head / (nv / nk) * dk;
                let q = &qkv[start..start + dk];
                let k = &qkv[kd + start..kd + start + dk];
                let value_start = (row * nv + head) * dv;
                let value = &qkv[2 * kd + head * dv..2 * kd + (head + 1) * dv];
                let raw_a = a[row * nv + head] + self.bias[head];
                let softplus = if raw_a > 20.0 {
                    raw_a
                } else {
                    raw_a.exp().ln_1p()
                };
                let beta = bf(sigmoid(b[row * nv + head]));
                let key_norm = (dot(k, k) + 1e-6).sqrt().recip();
                let query_norm = (dot(q, q) + 1e-6).sqrt().recip();
                let kh = (row * nv + head) * dk;
                for i in 0..dk {
                    normalized_k[kh + i] = k[i] * key_norm;
                    normalized_q[kh + i] = (q[i] * query_norm) / root_k;
                }
                values[value_start..value_start + dv].copy_from_slice(value);
                betas[row * nv + head] = beta;
                growth[row * nv + head] = -self.a_log[head].exp() * softplus;
            }
        }
        let mut output = vec![0.0; values.len()];
        let geometry = DeltaGeometry {
            heads: nv,
            key: dk,
            value: dv,
        };
        let inputs = DeltaInputs {
            q: &normalized_q,
            k: &normalized_k,
            v: &values,
            beta: &betas,
            growth: &growth,
        };
        if rows == 1 && state.initialized {
            delta_recurrent(geometry, inputs, &mut state.ssm, &mut output);
        } else {
            delta_chunk(geometry, inputs, &mut state.ssm, &mut output);
        }
        state.initialized = true;
        for (output, gate) in output.chunks_exact_mut(dv).zip(z.chunks_exact(dv)) {
            for v in output.iter_mut() {
                *v = bf(*v);
            }
            let rescale = (dot(output, output) / dv as f32 + c.rms_norm_eps)
                .sqrt()
                .recip();
            for ((out, &weight), &gate) in output.iter_mut().zip(&self.norm).zip(gate) {
                let v = bf(weight * bf(*out * rescale));
                *out = bf(v * sigmoid(gate));
            }
        }
        math.matmul(&self.out, &output, None)
    }
}

#[derive(Clone, Copy)]
struct DeltaGeometry {
    heads: usize,
    key: usize,
    value: usize,
}

struct DeltaInputs<'a> {
    q: &'a [f32],
    k: &'a [f32],
    v: &'a [f32],
    beta: &'a [f32],
    growth: &'a [f32],
}

fn delta_recurrent(d: DeltaGeometry, x: DeltaInputs<'_>, state: &mut [f32], output: &mut [f32]) {
    let mut product = vec![0.; d.value];
    let mut delta = vec![0.; d.value];
    for (head, ssm) in state.chunks_exact_mut(d.key * d.value).enumerate() {
        let k = &x.k[head * d.key..(head + 1) * d.key];
        let q = &x.q[head * d.key..(head + 1) * d.key];
        let v = &x.v[head * d.value..(head + 1) * d.value];
        let out = &mut output[head * d.value..(head + 1) * d.value];
        let decay = x.growth[head].exp();
        product.fill(0.0);
        for (row, &key) in ssm.chunks_exact_mut(d.value).zip(k) {
            for (slot, total) in row.iter_mut().zip(&mut product) {
                *slot *= decay;
                *total += *slot * key;
            }
        }
        for ((delta, &v), &p) in delta.iter_mut().zip(v).zip(&product) {
            *delta = (v - p) * x.beta[head];
        }
        for ((row, &key), &query) in ssm.chunks_exact_mut(d.value).zip(k).zip(q) {
            for ((slot, total), &delta) in row.iter_mut().zip(out.iter_mut()).zip(&delta) {
                *slot += key * delta;
                *total += *slot * query;
            }
        }
    }
}

fn add_scaled(to: &mut [f32], from: &[f32], coefficient: f32) {
    for (dst, &src) in to.iter_mut().zip(from) {
        *dst += coefficient * src;
    }
}

/// 64-row unit-lower-triangular DeltaNet update. The right hand sides are
/// beta-scaled value rows and cumulative-decay key rows.
fn delta_chunk(d: DeltaGeometry, x: DeltaInputs<'_>, state: &mut [f32], output: &mut [f32]) {
    let token_count = x.beta.len() / d.heads;
    for (head, ssm) in state.chunks_exact_mut(d.key * d.value).enumerate() {
        for base in (0..token_count).step_by(64) {
            let n = (token_count - base).min(64);
            let mut cum = Vec::with_capacity(n);
            let mut decay_sum = 0.;
            let key = |i: usize| {
                let row = ((base + i) * d.heads + head) * d.key;
                &x.k[row..row + d.key]
            };
            let query = |i: usize| {
                let row = ((base + i) * d.heads + head) * d.key;
                &x.q[row..row + d.key]
            };
            let mut v_solved = vec![0.; n * d.value];
            let mut k_solved = vec![0.; n * d.key];
            let mut intra = vec![0.; n * n];
            for i in 0..n {
                let row = (base + i) * d.heads + head;
                let beta = x.beta[row];
                decay_sum += x.growth[row];
                cum.push(decay_sum);
                let (older_v, remaining_v) = v_solved.split_at_mut(i * d.value);
                let (older_k, remaining_k) = k_solved.split_at_mut(i * d.key);
                let v = &mut remaining_v[..d.value];
                let k = &mut remaining_k[..d.key];
                for (dst, &src) in v.iter_mut().zip(&x.v[row * d.value..(row + 1) * d.value]) {
                    *dst = src * beta;
                }
                for (dst, &src) in k.iter_mut().zip(key(i)) {
                    *dst = (src * beta) * decay_sum.exp();
                }
                let scaled_key: Vec<_> = key(i).iter().map(|&v| v * beta).collect();
                for j in 0..=i {
                    let pair = (decay_sum - cum[j]).exp();
                    intra[i * n + j] = dot(query(i), key(j)) * pair;
                    if j < i {
                        let ut = dot(&scaled_key, key(j)) * pair;
                        add_scaled(v, &older_v[j * d.value..(j + 1) * d.value], -ut);
                        add_scaled(k, &older_k[j * d.key..(j + 1) * d.key], -ut);
                    }
                }
            }
            for (v, weights) in v_solved
                .chunks_exact_mut(d.value)
                .zip(k_solved.chunks_exact(d.key))
            {
                let mut projected = vec![0.; d.value];
                for (state_row, &weight) in ssm.chunks_exact(d.value).zip(weights) {
                    add_scaled(&mut projected, state_row, weight);
                }
                for (v, projection) in v.iter_mut().zip(projected) {
                    *v -= projection;
                }
            }
            for i in 0..n {
                let row = ((base + i) * d.heads + head) * d.value;
                let out = &mut output[row..row + d.value];
                let scale = cum[i].exp();
                for (state_row, &weight) in ssm.chunks_exact(d.value).zip(query(i)) {
                    add_scaled(out, state_row, weight * scale);
                }
                let mut recent = vec![0.; d.value];
                for (v, &weight) in v_solved
                    .chunks_exact(d.value)
                    .zip(&intra[i * n..i * n + i + 1])
                {
                    add_scaled(&mut recent, v, weight);
                }
                add_scaled(out, &recent, 1.0);
            }
            let chunk_decay = decay_sum.exp();
            for (column, state_row) in ssm.chunks_exact_mut(d.value).enumerate() {
                let mut recent = vec![0.; d.value];
                for (i, v) in v_solved.chunks_exact(d.value).enumerate() {
                    add_scaled(&mut recent, v, key(i)[column] * (decay_sum - cum[i]).exp());
                }
                for (state, recent) in state_row.iter_mut().zip(recent) {
                    *state = *state * chunk_decay + recent;
                }
            }
        }
    }
}

struct QsaWeights {
    q: Matrix,
    k: Matrix,
    v: Matrix,
    out: Matrix,
    q_norm: Vec<f32>,
    k_norm: Vec<f32>,
    index: Matrix,
    iq_norm: Vec<f32>,
    ik_norm: Vec<f32>,
}

impl QsaWeights {
    fn load(l: &Loader<'_>) -> Result<Self, String> {
        Ok(Self {
            q: l.matrix("q_proj.weight")?,
            k: l.matrix("k_proj.weight")?,
            v: l.matrix("v_proj.weight")?,
            out: l.matrix("o_proj.weight")?,
            q_norm: l.weight("q_norm.weight")?,
            k_norm: l.weight("k_norm.weight")?,
            index: l.matrix("indexer.index_qk_proj.weight")?,
            iq_norm: l.weight("indexer.q_layernorm.weight")?,
            ik_norm: l.weight("indexer.k_layernorm.weight")?,
        })
    }
}

#[derive(Clone, Default)]
struct QsaState {
    k: Vec<f32>,
    v: Vec<f32>,
    block_keys: Vec<f32>,
    raw_tail: Vec<f32>,
}

fn rope(row: &mut [f32], width: usize, rotary: usize, pos: usize, base: f32) {
    let half = rotary / 2;
    for j in 0..half {
        let frequency = base.powf((2 * j) as f32 / rotary as f32).recip() * pos as f32;
        let (sin, cos) = frequency.sin_cos();
        let (sin, cos) = (bf(sin), bf(cos));
        for head in row.chunks_exact_mut(width) {
            let (a, b) = (head[j], head[j + half]);
            head[j] = bf(bf(a * cos) - bf(b * sin));
            head[j + half] = bf(bf(b * cos) + bf(a * sin));
        }
    }
}

impl QsaWeights {
    fn forward(
        &self,
        math: &mut Math,
        c: &Qwen4Config,
        input: &[f32],
        state: &mut QsaState,
        base: usize,
    ) -> Result<(Vec<f32>, usize), String> {
        let (nh, nk, hd) = (c.num_attention_heads, c.num_key_value_heads, c.head_dim);
        let (ih, id) = (c.indexer_n_heads, c.indexer_head_dim);
        let ratio = c.indexer_compress_ratio;
        let budget = c.indexer_budget / ratio;
        let rotary = (hd as f32 * c.partial_rotary_factor) as usize;
        let theta = c.rope_theta as f32;
        let eps = c.rms_norm_eps;
        let qg = math.matmul(&self.q, input, None)?;
        let mut k = rms_1p(&math.matmul(&self.k, input, None)?, &self.k_norm, hd, eps);
        let v = math.matmul(&self.v, input, None)?;
        let index = math.matmul(&self.index, input, None)?;
        let mut output = vec![0.0; qg.len() / 2];
        let mut max_attended = 0;
        for (row, qg) in qg.chunks_exact(nh * 2 * hd).enumerate() {
            let pos = base + row;
            let mut q = rms_1p(
                &qg.chunks_exact(2 * hd)
                    .flat_map(|head| head[..hd].iter().copied())
                    .collect::<Vec<_>>(),
                &self.q_norm,
                hd,
                eps,
            );
            let key = &mut k[row * nk * hd..(row + 1) * nk * hd];
            rope(&mut q, hd, rotary, pos, theta);
            rope(key, hd, rotary, pos, theta);
            state.k.extend_from_slice(key);
            state
                .v
                .extend_from_slice(&v[row * nk * hd..(row + 1) * nk * hd]);
            let ix = &index[row * (ih + 1) * id..(row + 1) * (ih + 1) * id];
            state.raw_tail.extend_from_slice(&ix[ih * id..]);
            let complete = (pos + 1) / ratio;
            if state.raw_tail.len() == ratio * id {
                let mut avg = vec![0.0; id];
                for key in state.raw_tail.chunks_exact(id) {
                    for (acc, &value) in avg.iter_mut().zip(key) {
                        *acc += value;
                    }
                }
                for acc in &mut avg {
                    *acc = bf(*acc / ratio as f32);
                }
                let mut block = rms_1p(&avg, &self.ik_norm, id, eps);
                rope(&mut block, id, rotary, complete * ratio - ratio, theta);
                state.block_keys.extend(block);
                state.raw_tail.clear();
            }
            let mut blocks: Vec<usize> = (0..complete).collect();
            if complete > budget {
                let mut iq = rms_1p(&ix[..ih * id], &self.iq_norm, id, eps);
                rope(&mut iq, id, rotary, pos, theta);
                let scores: Vec<f32> = state
                    .block_keys
                    .chunks_exact(id)
                    .map(|key| {
                        iq.chunks_exact(id)
                            .map(|query| dot(query, key).max(0.0))
                            .sum::<f32>()
                            / (id as f32).sqrt()
                    })
                    .collect();
                blocks.sort_unstable_by(|&a, &b| scores[b].total_cmp(&scores[a]).then(a.cmp(&b)));
                blocks.truncate(budget);
                blocks.sort_unstable();
            }
            let selected: Vec<_> = blocks
                .into_iter()
                .flat_map(|block| block * ratio..(block + 1) * ratio)
                .chain(complete * ratio..=pos)
                .collect();
            max_attended = max_attended.max(selected.len());
            for head in 0..nh {
                let kh = head / (nh / nk) * hd;
                let query = &q[head * hd..(head + 1) * hd];
                let mut scores: Vec<_> = selected
                    .iter()
                    .map(|&token| {
                        let key = token * nk * hd + kh;
                        bf(bf(dot(query, &state.k[key..key + hd])) / (hd as f32).sqrt())
                    })
                    .collect();
                softmax(&mut scores);
                let dest = &mut output[(row * nh + head) * hd..(row * nh + head + 1) * hd];
                for (&key, weight) in selected.iter().zip(scores) {
                    let start = key * nk * hd + kh;
                    let weight = bf(weight);
                    for (dest, &value) in dest.iter_mut().zip(&state.v[start..start + hd]) {
                        *dest += weight * value;
                    }
                }
                let gate = &qg[(2 * head + 1) * hd..(2 * head + 2) * hd];
                for (dest, &gate) in dest.iter_mut().zip(gate) {
                    *dest = bf(bf(*dest) * bf(sigmoid(gate)));
                }
            }
        }
        Ok((math.matmul(&self.out, &output, None)?, max_attended))
    }
}

struct PleWeights {
    key: Matrix,
    value: Matrix,
    key_norm: Vec<f32>,
    query_norm: Vec<f32>,
    conv_norm: Vec<f32>,
    conv: Vec<f32>,
    multipliers: Vec<i64>,
    vocab_sizes: Vec<i64>,
    offsets: Vec<i64>,
    shards: Vec<String>,
    rows_per_shard: usize,
    row_width: usize,
    scale: Option<f32>,
}

#[derive(Clone)]
struct PleState {
    ids: Vec<u32>,
    conv: Vec<f32>,
}

impl PleWeights {
    fn load(loader: &Loader<'_>, c: &Qwen4Config) -> Result<Self, String> {
        let embedding = loader.at("ple_embedding.");
        let table = embedding.at("ngram_embedding.");
        let shards: Vec<_> = (0..c.split_ngram_parts)
            .map(|i| format!("{}shard_{i}.weight", table.prefix))
            .collect();
        let first = table.tensor("shard_0.weight")?;
        first.expect_dtype(c.ple_dtype())?;
        let &[rows_per_shard, row_width] = first.meta.shape.as_slice() else {
            return Err("invalid PLE shard geometry".into());
        };
        if rows_per_shard == 0
            || row_width * (c.ngram_size - 1) * c.heads_per_ngram != c.ple_embed_dim
        {
            return Err("invalid PLE embedding dimension".into());
        }
        let vocab_sizes = embedding.integers("ngram_heads_vocab_sizes")?;
        let offsets = embedding.integers("ngram_heads_offsets")?;
        crate::qwen4_config::validate_ple_ranges(
            &offsets,
            &vocab_sizes,
            rows_per_shard,
            c.split_ngram_parts,
        )?;
        Ok(Self {
            key: loader.matrix("key_proj.weight")?,
            value: loader.matrix("value_proj.weight")?,
            key_norm: loader.weight("norm_key.weight")?,
            query_norm: loader.weight("norm_query.weight")?,
            conv_norm: loader.weight("norm_conv.weight")?,
            conv: loader.weight("conv1d.weight")?,
            multipliers: embedding.integers("layer_multipliers")?,
            vocab_sizes,
            offsets,
            shards,
            rows_per_shard,
            row_width,
            scale: (c.ple_dtype() == DType::F8E4M3)
                .then(|| table.scalar("weight_scale"))
                .transpose()?,
        })
    }

    fn embedding(
        &self,
        c: &Qwen4Config,
        archive: &ShardedSafetensors,
        state: &mut PleState,
        ids: &[u32],
    ) -> Result<Vec<f32>, String> {
        let shard_data: Vec<_> = self
            .shards
            .iter()
            .map(|name| archive.get(name).map(|(_, t)| t.data))
            .collect::<Result<_, _>>()?;
        let row_bytes = self.row_width * c.ple_dtype().element_size_bytes();
        let mut output = Vec::with_capacity(c.ple_embed_dim * ids.len());
        for &token in ids {
            let mut hash = i64::from(token).wrapping_mul(self.multipliers[0]);
            let mut reset = false;
            for order in 1..c.ngram_size {
                let previous = state.ids[state.ids.len() - order];
                reset |= previous == c.ple_eos_token_id;
                let previous = if reset { c.ple_eos_token_id } else { previous };
                hash ^= i64::from(previous).wrapping_mul(self.multipliers[order]);
                let range = (order - 1) * c.heads_per_ngram..order * c.heads_per_ngram;
                for head in range {
                    let row = hash.rem_euclid(self.vocab_sizes[head]) + self.offsets[head];
                    let row = usize::try_from(row).map_err(|_| "negative PLE row")?;
                    let offset = row % self.rows_per_shard * row_bytes;
                    let data = shard_data
                        .get(row / self.rows_per_shard)
                        .and_then(|shard| shard.get(offset..offset + row_bytes))
                        .ok_or("PLE table row out of range")?;
                    if let Some(scale) = self.scale {
                        output.extend(data.iter().map(|&code| bf(fp8(code) * scale)));
                    } else {
                        output.extend(
                            data.as_chunks::<2>()
                                .0
                                .iter()
                                .map(|&v| fp(u16::from_le_bytes(v))),
                        );
                    }
                }
            }
            state.ids.rotate_left(1);
            *state.ids.last_mut().expect("PLE has at least two orders") = token;
        }
        Ok(output)
    }

    fn forward(
        &self,
        math: &mut Math,
        c: &Qwen4Config,
        archive: &ShardedSafetensors,
        state: &mut PleState,
        ids: &[u32],
        x: &mut [f32],
    ) -> Result<(), String> {
        let h = c.hidden_size;
        let width = h * c.hc_count;
        let emb = self.embedding(c, archive, state, ids)?;
        let key = rms_1p(
            &math.matmul(&self.key, &emb, None)?,
            &self.key_norm,
            h,
            c.rms_norm_eps,
        );
        let val = math.matmul(&self.value, &emb, None)?;
        let query = rms_1p(x, &self.query_norm, h, c.rms_norm_eps);
        let mut gated = Vec::with_capacity(x.len());
        for (i, (k, q)) in key.chunks_exact(h).zip(query.chunks_exact(h)).enumerate() {
            let product: f32 = k.iter().zip(q).map(|(&a, &b)| bf(a * b)).sum();
            let score = bf(bf(product) / (h as f32).sqrt());
            let gate = bf(bf(score.abs().max(bf(1e-6)).sqrt()) * score.signum());
            let gate = bf(sigmoid(gate));
            let row = i / c.hc_count;
            gated.extend(val[row * h..(row + 1) * h].iter().map(|&v| bf(v * gate)));
        }
        let normalized = rms_1p(&gated, &self.conv_norm, h, c.rms_norm_eps);
        let conv = depth_conv(
            &normalized,
            &mut state.conv,
            &self.conv,
            width,
            c.ngram_size,
        );
        for ((x, gated), conv) in x.iter_mut().zip(gated).zip(conv) {
            *x = bf(*x + bf(gated + conv));
        }
        Ok(())
    }
}

struct ExpertProjection {
    matrix: Matrix,
    input_scale: Option<f32>,
}

impl ExpertProjection {
    fn load(loader: &Loader<'_>, mode: ExpertMode) -> Result<Self, String> {
        let packed = loader.tensor("weight")?;
        packed.expect_dtype(DType::U8)?;
        let &[n, packed_k] = packed.meta.shape.as_slice() else {
            return Err("invalid packed expert shape".into());
        };
        let k = packed_k * 2;
        let scales = loader.tensor("weight_scale")?;
        scales.expect_shape(&[n, k / 16])?;
        let global = loader.scalar("weight_scale_2")?;
        let mut dense = Vec::with_capacity(n * k);
        for (index, &value) in packed.data.iter().enumerate() {
            let scale = fp8(scales.data[index / 8]);
            for code in [value & 15, value >> 4] {
                let v = E2M1[usize::from(code & 7)];
                let signed = if code & 8 == 0 { v } else { -v };
                dense.push((signed * scale) * global);
            }
        }
        let input_scale = (mode == ExpertMode::W4A4)
            .then(|| loader.scalar("input_scale"))
            .transpose()?;
        Ok(Self {
            matrix: Matrix::dequantized(&dense, n, k, mode, loader.stream)?,
            input_scale,
        })
    }

    fn run(&self, math: &mut Math, input: &[f32]) -> Result<Vec<f32>, String> {
        math.matmul(&self.matrix, input, self.input_scale)
    }
}

struct Expert {
    gate: ExpertProjection,
    up: ExpertProjection,
    down: ExpertProjection,
}

struct Moe {
    router: Matrix,
    shared_gate: Matrix,
    shared_up: Matrix,
    shared_down: Matrix,
    shared_scalar: Matrix,
    experts: Vec<Expert>,
}

fn swiglu(mut gate: Vec<f32>, up: &[f32]) -> Vec<f32> {
    for (g, &u) in gate.iter_mut().zip(up) {
        *g = bf(bf(silu(*g)) * u);
    }
    gate
}

impl Moe {
    fn load(l: &Loader<'_>, c: &Qwen4Config, mode: ExpertMode) -> Result<Self, String> {
        let mut experts = Vec::with_capacity(c.num_experts);
        for id in 0..c.num_experts {
            let l = l.at(&format!("experts.{id}."));
            experts.push(Expert {
                gate: ExpertProjection::load(&l.at("gate_proj."), mode)?,
                up: ExpertProjection::load(&l.at("up_proj."), mode)?,
                down: ExpertProjection::load(&l.at("down_proj."), mode)?,
            });
        }
        Ok(Self {
            router: l.matrix("gate.weight")?,
            shared_gate: l.matrix("shared_expert.gate_proj.weight")?,
            shared_up: l.matrix("shared_expert.up_proj.weight")?,
            shared_down: l.matrix("shared_expert.down_proj.weight")?,
            shared_scalar: l.matrix("shared_expert_gate.weight")?,
            experts,
        })
    }

    fn forward(
        &self,
        math: &mut Math,
        c: &Qwen4Config,
        x: &[f32],
        normalize: bool,
    ) -> Result<Vec<f32>, String> {
        let h = c.hidden_size;
        let gates = math.matmul(&self.shared_gate, x, None)?;
        let ups = math.matmul(&self.shared_up, x, None)?;
        let shared = math.matmul(&self.shared_down, &swiglu(gates, &ups), None)?;
        let shared_weights = math.matmul(&self.shared_scalar, x, None)?;
        let mut logits = math.matmul(&self.router, x, None)?;
        let mut assignments = vec![Vec::new(); self.experts.len()];
        for (row, probs) in logits.chunks_exact_mut(self.experts.len()).enumerate() {
            softmax(probs);
            let mut experts: Vec<_> = (0..probs.len()).collect();
            experts.sort_unstable_by(|&a, &b| probs[b].total_cmp(&probs[a]).then(a.cmp(&b)));
            let experts = &experts[..c.num_experts_per_tok];
            let denom = if normalize {
                experts.iter().map(|&id| probs[id]).sum::<f32>()
            } else {
                1.0
            };
            for &id in experts {
                assignments[id].push((row, bf(probs[id] / denom)));
            }
        }
        let mut output = vec![0.0; x.len()];
        for (expert, rows) in self.experts.iter().zip(assignments) {
            if rows.is_empty() {
                continue;
            }
            let input: Vec<_> = rows
                .iter()
                .flat_map(|&(row, _)| x[row * h..(row + 1) * h].iter().copied())
                .collect();
            let gates = expert.gate.run(math, &input)?;
            let ups = expert.up.run(math, &input)?;
            let output_rows = expert.down.run(math, &swiglu(gates, &ups))?;
            for ((row, prob), values) in rows.into_iter().zip(output_rows.chunks_exact(h)) {
                for (out, &value) in output[row * h..(row + 1) * h].iter_mut().zip(values) {
                    *out = bf(*out + bf(prob * value));
                }
            }
        }
        for ((dest, src), gate) in output
            .chunks_exact_mut(h)
            .zip(shared.chunks_exact(h))
            .zip(shared_weights)
        {
            let weight = bf(sigmoid(gate));
            for (dest, &v) in dest.iter_mut().zip(src) {
                *dest = bf(*dest + bf(v * weight));
            }
        }
        Ok(output)
    }
}

enum Attention {
    Delta(Box<DeltaWeights>),
    Qsa(Box<QsaWeights>),
}

struct Layer {
    attn_mix: Hyper,
    mlp_mix: Hyper,
    attention: Attention,
    moe: Moe,
    ple: Option<PleWeights>,
}

#[derive(Clone)]
enum AttentionState {
    Delta(DeltaState),
    Qsa(QsaState),
}

#[derive(Clone)]
struct LayerState {
    attention: AttentionState,
    ple: Option<PleState>,
}

#[derive(Clone)]
struct SequenceState {
    layers: Vec<LayerState>,
    pos: usize,
}

impl SequenceState {
    fn new(c: &Qwen4Config) -> Self {
        let ple = c.ple_layers_zero_based();
        let width = c.hc_count * c.hidden_size;
        let conv = (c.linear_conv_kernel_dim - 1)
            * (2 * c.linear_num_key_heads * c.linear_key_head_dim
                + c.linear_num_value_heads * c.linear_value_head_dim);
        let ssm = c.linear_num_value_heads * c.linear_key_head_dim * c.linear_value_head_dim;
        let layers = c
            .layer_kinds
            .iter()
            .enumerate()
            .map(|(index, layer)| LayerState {
                attention: match layer {
                    Qwen4LayerKind::LinearAttention => AttentionState::Delta(DeltaState {
                        conv: vec![0.; conv],
                        ssm: vec![0.; ssm],
                        initialized: false,
                    }),
                    Qwen4LayerKind::FullAttention => AttentionState::Qsa(QsaState::default()),
                },
                ple: ple.contains(&index).then(|| PleState {
                    ids: vec![c.ple_eos_token_id; c.ngram_size - 1],
                    conv: vec![0.; (c.ple_conv_kernel_size - 1) * c.ngram_size * width],
                }),
            })
            .collect();
        Self { layers, pos: 0 }
    }
}

struct ReferenceWeights {
    layers: Vec<Layer>,
    embed: DeviceBuffer,
    embed_host: Vec<f32>,
    head: Matrix,
    mixer: Hyper,
    archive: ShardedSafetensors,
    norm_topk: bool,
    config: Qwen4Config,
}

struct ReferenceBackend {
    math: Math,
    weights: ReferenceWeights,
    state: SequenceState,
    pending: Vec<SequenceState>,
    ctx: CudaContext,
}

impl ReferenceBackend {
    fn load(
        dir: &Path,
        c: &Qwen4Config,
        ctx: CudaContext,
        mode: ExpertMode,
    ) -> Result<Self, String> {
        ctx.set_current().map_err(cuda_err)?;
        let kernels = InklingKernels::load().map_err(cuda_err)?;
        let stream = CudaStream::new().map_err(cuda_err)?;
        let archive = ShardedSafetensors::open_dir(dir)?;
        let root = Loader {
            archive: &archive,
            stream: &stream,
            prefix: TEXT_PREFIX.into(),
        };
        let ple_layers = c.ple_layers_zero_based();
        let mut layers = Vec::with_capacity(c.num_hidden_layers);
        for (index, kind) in c.layer_kinds.iter().enumerate() {
            let l = root.at(&format!("layers.{index}."));
            let attention = match kind {
                Qwen4LayerKind::LinearAttention => {
                    Attention::Delta(Box::new(DeltaWeights::load(&l.at("linear_attn."))?))
                }
                Qwen4LayerKind::FullAttention => {
                    Attention::Qsa(Box::new(QsaWeights::load(&l.at("self_attn."))?))
                }
            };
            layers.push(Layer {
                attn_mix: Hyper::load(&l.at("attn_hyper_connection."), true)?,
                mlp_mix: Hyper::load(&l.at("mlp_hyper_connection."), true)?,
                attention,
                moe: Moe::load(&l.at("mlp."), c, mode)?,
                ple: ple_layers
                    .contains(&index)
                    .then(|| PleWeights::load(&l.at("ple."), c))
                    .transpose()?,
            });
        }
        let embed_tensor = root.tensor("embed_tokens.weight")?;
        embed_tensor.expect_shape(&[c.vocab_size, c.hidden_size])?;
        let embed_host = tensor_floats(embed_tensor)?;
        let embed = upload(embed_tensor.data, &stream)?;
        let head = Matrix::from_tensor(archive.get("lm_head.weight")?.1, &stream)?;
        if (head.n, head.k) != (c.vocab_size, c.hidden_size) {
            return Err("Qwen4 head shape does not match the config".into());
        }
        let mixer = Hyper::load(&root.at("hyper_connection_mixer."), false)?;
        let config_text = std::fs::read(dir.join("config.json")).map_err(|e| e.to_string())?;
        let config_json: serde_json::Value =
            serde_json::from_slice(&config_text).map_err(|e| e.to_string())?;
        let norm_topk = config_json["text_config"]["norm_topk_prob"]
            .as_bool()
            .unwrap_or(true);
        Ok(Self {
            math: Math {
                x: None,
                y: None,
                kernels,
                stream,
            },
            weights: ReferenceWeights {
                layers,
                embed,
                embed_host,
                head,
                mixer,
                archive,
                norm_topk,
                config: c.clone(),
            },
            state: SequenceState::new(c),
            pending: Vec::new(),
            ctx,
        })
    }
}

impl ReferenceWeights {
    fn run(
        &self,
        math: &mut Math,
        state: &mut SequenceState,
        ids: &[u32],
        tap_layers: &[usize],
        mode: Qwen4TapMode,
    ) -> Result<Qwen4Batch, String> {
        let c = &self.config;
        let h = c.hidden_size;
        let width = h * c.hc_count;
        let mut x = Vec::with_capacity(ids.len() * width);
        for &id in ids {
            let start = id as usize * h;
            for _ in 0..c.hc_count {
                x.extend_from_slice(&self.embed_host[start..start + h]);
            }
        }
        let mut taps = vec![0; ids.len() * tap_layers.len() * h];
        let mut capture = |layer, rows: &[f32]| {
            for (slot, _) in tap_layers
                .iter()
                .enumerate()
                .filter(|&(_, &id)| id == layer)
            {
                for (row, values) in rows.chunks_exact(h).enumerate() {
                    let start = (row * tap_layers.len() + slot) * h;
                    for (dest, &value) in taps[start..start + h].iter_mut().zip(values) {
                        *dest = bf_bits(value);
                    }
                }
            }
        };
        let mut max_attended = 0;
        for (index, (layer, cache)) in self.layers.iter().zip(&mut state.layers).enumerate() {
            if let (Some(ple), Some(ple_cache)) = (&layer.ple, &mut cache.ple) {
                ple.forward(math, c, &self.archive, ple_cache, ids, &mut x)?;
            }
            let (input, normed) = layer.attn_mix.mix(math, c, &x)?;
            match mode {
                Qwen4TapMode::AttnHcMixInput => capture(index, &input),
                Qwen4TapMode::AttnHcMixNext if index > 0 => capture(index - 1, &input),
                _ => {}
            }
            let result = match (&layer.attention, &mut cache.attention) {
                (Attention::Delta(weights), AttentionState::Delta(st)) => {
                    weights.forward(math, c, &input, st)?
                }
                (Attention::Qsa(weights), AttentionState::Qsa(st)) => {
                    let (result, count) = weights.forward(math, c, &input, st, state.pos)?;
                    max_attended = max_attended.max(count);
                    result
                }
                _ => return Err("invalid Qwen4 attention state".into()),
            };
            layer.attn_mix.combine(math, c, &mut x, &normed, &result)?;
            let (input, normed) = layer.mlp_mix.mix(math, c, &x)?;
            let result = layer.moe.forward(math, c, &input, self.norm_topk)?;
            layer.mlp_mix.combine(math, c, &mut x, &normed, &result)?;
            if tap_layers.contains(&index) {
                match mode {
                    Qwen4TapMode::Stream0 => {
                        let first: Vec<_> = x
                            .chunks_exact(width)
                            .flat_map(|row| row[..h].iter().copied())
                            .collect();
                        capture(index, &first);
                    }
                    Qwen4TapMode::StreamMean => {
                        let mean: Vec<_> = x
                            .chunks_exact(width)
                            .flat_map(|row| {
                                (0..h).map(move |i| {
                                    bf(row.iter().skip(i).step_by(h).copied().sum::<f32>()
                                        / c.hc_count as f32)
                                })
                            })
                            .collect();
                        capture(index, &mean);
                    }
                    _ => {}
                }
            }
        }
        let (mixed, _) = self.mixer.mix(math, c, &x)?;
        if mode == Qwen4TapMode::AttnHcMixNext {
            capture(self.layers.len() - 1, &mixed);
        }
        let logits = math.matmul(&self.head, &mixed, None)?;
        state.pos += ids.len();
        Ok(Qwen4Batch {
            logits,
            taps,
            qsa_max_attended: max_attended,
        })
    }
}

impl Qwen4Backend for ReferenceBackend {
    fn ctx(&self) -> &CudaContext {
        &self.ctx
    }
    fn stream(&self) -> &CudaStream {
        &self.math.stream
    }
    fn common_kernels(&self) -> &InklingKernels {
        &self.math.kernels
    }
    fn embed_ptr(&self) -> u64 {
        self.weights.embed.as_device_ptr()
    }
    fn unembed_ptr(&self) -> u64 {
        self.weights.head.buffer.as_device_ptr()
    }

    fn reset(&mut self) -> Result<(), String> {
        self.state = SequenceState::new(&self.weights.config);
        self.pending.clear();
        Ok(())
    }

    fn forward(
        &mut self,
        tokens: &[u32],
        taps: &[usize],
        mode: Qwen4TapMode,
        verify: bool,
    ) -> Result<Qwen4Batch, String> {
        self.pending.clear();
        let mut state = self.state.clone();
        if !verify {
            let result = self
                .weights
                .run(&mut self.math, &mut state, tokens, taps, mode)?;
            self.state = state;
            return Ok(result);
        }
        let mut output = Qwen4Batch {
            logits: Vec::new(),
            taps: Vec::new(),
            qsa_max_attended: 0,
        };
        for token in tokens {
            let row = self.weights.run(
                &mut self.math,
                &mut state,
                std::slice::from_ref(token),
                taps,
                mode,
            )?;
            output.logits.extend(row.logits);
            output.taps.extend(row.taps);
            output.qsa_max_attended = output.qsa_max_attended.max(row.qsa_max_attended);
            self.pending.push(state.clone());
        }
        Ok(output)
    }

    fn commit(&mut self, count: usize) -> Result<(), String> {
        if count > self.pending.len() {
            return Err("reference backend lacks the verified state".into());
        }
        if count != 0 {
            self.state = self.pending.swap_remove(count - 1);
        }
        self.pending.clear();
        Ok(())
    }
}

impl crate::qwen4_batch::Qwen4PagedEngine for Qwen4Engine {
    fn bind_serving_state(
        &mut self,
        state: Qwen4DeviceStateView,
        qsa: Vec<bare_cuda::qwen4_kernels::QsaCache>,
    ) -> Result<(), String> {
        self.backend.ctx().set_current().map_err(cuda_err)?;
        let pos = state.pos;
        self.backend.bind_serving_state(state, qsa)?;
        if pos != 0 {
            return Err("a Qwen4 serving lane binds an empty sequence".into());
        }
        self.prefix.clear();
        self.pending.clear();
        self.committed = Logits::default();
        self.rows = Logits::default();
        self.rows_committed = false;
        self.max_attended = 0;
        if let Some((accept, verify)) = self.paged_prewarm.take() {
            if !accept.is_empty() {
                self.prewarm_accept_graphs(&accept)?;
            }
            if !verify.is_empty() {
                self.prewarm_verify_graphs(&verify)?;
            }
        }
        Ok(())
    }

    fn publish_restored_prefix(&mut self, tokens: &[u32]) -> Result<(), String> {
        self.adopt_restored(tokens.to_vec())
    }
}

/// A slot whose owned value is dropped explicitly during lane teardown.
trait TeardownSlot {
    fn drop_now(&mut self);
}

impl<T> TeardownSlot for Option<T> {
    fn drop_now(&mut self) {
        drop(self.take());
    }
}

/// Drop slots in the caller's named order rather than Rust's field-declaration order.
fn drop_teardown_slots(slots: &mut [&mut dyn TeardownSlot]) {
    for slot in slots.iter_mut() {
        slot.drop_now();
    }
}

/// One paged CUDA Qwen4 serving lane of [`Qwen4Engine::load_paged_cuda_lanes`]: the paged
/// lane plus its adapter switch (per-lane `select_lora`).
struct CudaPagedQwen4Lane {
    lane: Option<crate::qwen4_batch::Qwen4PagedLane<Qwen4Engine>>,
    lora: Option<Arc<LoraSwitch>>,
    // These slots are taken explicitly by `Drop`: the lane (including its drafter graphs
    // and buffers) must go before the shared weights and the final context reference.
    _weights: Option<Arc<crate::qwen4_weights::Qwen4Weights>>,
    _ctx: Option<CudaContext>,
}

impl CudaPagedQwen4Lane {
    fn lane(&self) -> &crate::qwen4_batch::Qwen4PagedLane<Qwen4Engine> {
        self.lane.as_ref().expect("Qwen4 lane is present")
    }

    fn lane_mut(&mut self) -> &mut crate::qwen4_batch::Qwen4PagedLane<Qwen4Engine> {
        self.lane.as_mut().expect("Qwen4 lane is present")
    }

    fn ctx(&self) -> &CudaContext {
        self._ctx.as_ref().expect("Qwen4 CUDA context is present")
    }

    fn lora(&self) -> &LoraSwitch {
        self.lora.as_ref().expect("Qwen4 LoRA switch is present")
    }
}

impl Drop for CudaPagedQwen4Lane {
    fn drop(&mut self) {
        if let Some(ctx) = self._ctx.as_ref() {
            if let Err(error) = ctx.synchronize() {
                eprintln!("Qwen4 lane teardown synchronization failed: {error}");
            }
        }
        // Named order: graphs/buffers and lane first, then adapter/weights, context last.
        // Taking every slot also prevents the automatic field drops from repeating them.
        let mut slots: [&mut dyn TeardownSlot; 4] = [
            &mut self.lane,
            &mut self.lora,
            &mut self._weights,
            &mut self._ctx,
        ];
        drop_teardown_slots(&mut slots);
    }
}

impl BareModelEngine for CudaPagedQwen4Lane {
    fn model_type(&self) -> &'static str {
        self.lane().model_type()
    }
    fn eos_token_id(&self) -> u32 {
        self.lane().eos_token_id()
    }
    fn vocab_size(&self) -> usize {
        self.lane().vocab_size()
    }
    fn max_seq_len(&self) -> usize {
        self.lane().max_seq_len()
    }
    fn pos(&self) -> usize {
        self.lane().pos()
    }
    fn reset_caches(&mut self) -> Result<(), String> {
        self.ctx().set_current().map_err(cuda_err)?;
        self.lane_mut().reset_caches()
    }
    fn prefix_reuse_len(&self, prompt: &[u32]) -> usize {
        self.lane().prefix_reuse_len(prompt)
    }
    fn prefill(&mut self, tokens: &[u32]) -> Result<u32, String> {
        self.ctx().set_current().map_err(cuda_err)?;
        self.lane_mut().prefill(tokens)
    }
    fn decode_step(&mut self, token: u32) -> Result<u32, String> {
        self.ctx().set_current().map_err(cuda_err)?;
        self.lane_mut().decode_step(token)
    }
    fn logits(&self) -> &[f32] {
        let _ = self.ctx().set_current();
        self.lane().logits()
    }
}

impl crate::qwen4_batch::Qwen4ServingLane for CudaPagedQwen4Lane {
    fn with_checkpoint(
        &mut self,
        session: &crate::qwen4_batch::LaneCheckpoint,
        op: &mut crate::qwen4_batch::LaneOperation<'_>,
    ) -> crate::prefix_cache::ssd_cache::v2_store::StoreResult<()> {
        self.lane_mut().with_checkpoint(session, op)
    }
    fn publish_checkpoint(&mut self, tokens: &[u32]) -> Result<(), String> {
        self.lane_mut().publish_checkpoint(tokens)
    }

    fn prefill_observed(
        &mut self,
        tokens: &[u32],
        on_chunk: &mut dyn FnMut(usize) -> Result<(), String>,
    ) -> Result<u32, String> {
        self.ctx().set_current().map_err(cuda_err)?;
        self.lane_mut().prefill_observed(tokens, on_chunk)
    }

    fn start(&mut self) -> Result<(), String> {
        self.ctx().set_current().map_err(cuda_err)?;
        self.lane_mut().start()
    }
    fn release(&mut self) -> Result<(), String> {
        self.ctx().set_current().map_err(cuda_err)?;
        self.lane_mut().release()
    }
    fn eos_ids(&self) -> &[u32] {
        self.lane().eos_ids()
    }
    fn select_lora(
        &mut self,
        name: Option<&str>,
    ) -> Result<crate::lora::AdapterFingerprint, String> {
        self.ctx().set_current().map_err(cuda_err)?;
        self.lora().request(name)
    }
    fn restore_turn(
        &mut self,
        cache: &mut crate::qwen4_cache::Qwen4PrefixCache,
        prompt: &[u32],
    ) -> Result<Option<crate::qwen4_batch::CacheReuse>, String> {
        self.ctx().set_current().map_err(cuda_err)?;
        self.lane_mut().restore_turn(cache, prompt)
    }
    fn store_turn(
        &mut self,
        cache: &mut crate::qwen4_cache::Qwen4PrefixCache,
        tokens: &[u32],
    ) -> Result<bool, String> {
        self.ctx().set_current().map_err(cuda_err)?;
        self.lane_mut().store_turn(cache, tokens)
    }
    fn supports_suffix_lookup(&self) -> bool {
        self.lane().supports_suffix_lookup()
    }
    fn draft_limit(&self) -> usize {
        self.lane().draft_limit()
    }
    fn draft(
        &mut self,
        anchor: u32,
        count: usize,
        sampling: &crate::sampling::SamplingParams,
        rng: &mut crate::sampling::Rng,
    ) -> Result<crate::qwen4_batch::ServingDraft, String> {
        self.ctx().set_current().map_err(cuda_err)?;
        self.lane_mut().draft(anchor, count, sampling, rng)
    }
    fn verify(&mut self, tokens: &[u32]) -> Result<(), String> {
        self.ctx().set_current().map_err(cuda_err)?;
        self.lane_mut().verify(tokens)
    }
    fn commit(&mut self, count: usize) -> Result<(), String> {
        self.ctx().set_current().map_err(cuda_err)?;
        self.lane_mut().commit(count)
    }
    fn vmm_stats(&self) -> Option<bare_cuda::vmm::VmmSlabStats> {
        self.lane().vmm_stats()
    }
    fn vmm_denied_total(&self) -> u64 {
        self.lane().vmm_denied_total()
    }
}

#[cfg(test)]
mod tests {
    use super::{checked_logits_len, drop_teardown_slots, first_argmax, remaining_capacity, dflash2_live_window_start, TeardownSlot};
    use std::cell::RefCell;
    use std::rc::Rc;

    #[test]
    fn qwen4_boundaries_return_errors_instead_of_panicking() {
        assert!(checked_logits_len(usize::MAX, 2).is_err());
        assert!(checked_logits_len(0, 10).is_err());
        assert!(remaining_capacity(8, 9, 1).is_err());
        assert!(remaining_capacity(8, 8, 1).is_err());
        assert!(first_argmax(&[], 10).is_err());
        assert!(first_argmax(&[10], 10).is_err());
        assert_eq!(first_argmax(&[7], 10).unwrap(), 7);
    }


    struct DropProbe {
        name: &'static str,
        events: Rc<RefCell<Vec<&'static str>>>,
    }

    impl Drop for DropProbe {
        fn drop(&mut self) {
            self.events.borrow_mut().push(self.name);
        }
    }

    #[test]
    fn teardown_slots_drop_in_named_order() {
        let events = Rc::new(RefCell::new(Vec::new()));
        let probe = |name| {
            Some(DropProbe {
                name,
                events: Rc::clone(&events),
            })
        };
        let mut lane = probe("lane");
        let mut lora = probe("lora");
        let mut weights = probe("weights");
        let mut ctx = probe("ctx");
        {
            let mut slots: [&mut dyn TeardownSlot; 4] =
                [&mut lane, &mut lora, &mut weights, &mut ctx];
            drop_teardown_slots(&mut slots);
        }
        assert_eq!(&*events.borrow(), &["lane", "lora", "weights", "ctx"]);
    }

    #[test]
    fn dflash2_window_start_covers_exactly_the_overwritten_rows() {
        let ring = 2048;
        assert_eq!(dflash2_live_window_start(0, ring), 0);
        assert_eq!(dflash2_live_window_start(ring, ring), 0);
        assert_eq!(dflash2_live_window_start(ring + 1, ring), 1);
        assert_eq!(dflash2_live_window_start(100_000, ring), 97_952);
        assert_eq!(dflash2_live_window_start(100_000, 0), 100_000);
        // The final ring_len rows are always kept; one more token evicts exactly one.
        for len in [1, 2, ring - 1, ring, ring + 1, 4097, 8192, 100_000] {
            let start = dflash2_live_window_start(len, ring);
            assert_eq!(len - start, len.min(ring));
        }
    }
}
