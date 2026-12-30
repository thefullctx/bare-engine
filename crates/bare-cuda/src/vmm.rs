//! Stable virtual addresses with a physically backed prefix. Make the owning
//! context current before use. Order consumers after zeroing on the supplied
//! stream and finish external GPU accesses before shrinking or dropping slabs.
use crate::{check, ffi::*, CudaDevice, CudaError, CudaEvent, CudaStream, DeviceBuffer};
use std::{fmt, ptr};

pub(super) fn allocation_prop(id: CUdevice) -> CUmemAllocationProp {
    CUmemAllocationProp {
        allocation_type: CU_MEM_ALLOCATION_TYPE_PINNED,
        requested_handle_types: CU_MEM_HANDLE_TYPE_NONE,
        location: CUmemLocation {
            location_type: CU_MEM_LOCATION_TYPE_DEVICE,
            id,
        },
        win32_handle_meta_data: ptr::null_mut(),
        alloc_flags: Default::default(),
    }
}

pub const BARE_DISABLE_VMM_ENV: &str = "BARE_DISABLE_VMM";
pub const DEFAULT_VMM_GRANULARITY_BYTES: usize = 2 * 1024 * 1024;

pub fn parse_vmm_disabled_env(val: Option<&str>) -> bool {
    matches!(
        val.unwrap_or_default().trim().to_ascii_lowercase().as_str(),
        "1" | "true" | "yes" | "on"
    )
}

pub fn vmm_disabled_by_env() -> bool {
    parse_vmm_disabled_env(std::env::var(BARE_DISABLE_VMM_ENV).ok().as_deref())
}

/// Opts in to releasing KV granules whenever an engine resets its caches.
pub const BARE_VMM_SHRINK_ENV: &str = "BARE_VMM_SHRINK";

pub fn parse_vmm_shrink_env(val: Option<&str>) -> bool {
    matches!(
        val.unwrap_or_default().trim().to_ascii_lowercase().as_str(),
        "1" | "true" | "yes" | "on"
    )
}

pub fn vmm_shrink_enabled_by_env() -> bool {
    parse_vmm_shrink_env(std::env::var(BARE_VMM_SHRINK_ENV).ok().as_deref())
}

extern "C" {
    fn cuCtxGetDevice(device: *mut CUdevice) -> CUresult;
}

/// Ordinal of the calling thread's current device, where slabs must be created.
pub fn current_device_ordinal() -> Result<i32, CudaError> {
    let mut handle: CUdevice = 0;
    check(unsafe { cuCtxGetDevice(&mut handle) }, "cuCtxGetDevice")?;
    for ordinal in 0..CudaDevice::count()? {
        if CudaDevice::get(ordinal)?.handle() == handle {
            return Ok(ordinal);
        }
    }
    Err(CudaError {
        code: 101,
        name: "CUDA_ERROR_INVALID_DEVICE".into(),
        message: format!("no ordinal for current device {handle}"),
        op: "cuCtxGetDevice",
    })
}

#[derive(Debug, Clone, Copy)]
pub struct VmmCapabilities {
    pub device_ordinal: i32,
    pub supported: bool,
    pub recommended_granularity_bytes: usize,
    pub disabled_by_env: bool,
}

impl VmmCapabilities {
    pub fn probe(device: &CudaDevice) -> Result<Self, CudaError> {
        let supported = device.supports_vmm()?;
        Ok(Self {
            device_ordinal: device.ordinal,
            supported,
            recommended_granularity_bytes: if supported {
                device.vmm_granularity_bytes()?
            } else {
                DEFAULT_VMM_GRANULARITY_BYTES
            },
            disabled_by_env: vmm_disabled_by_env(),
        })
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VmmBackingMode {
    Vmm,
    EagerFallbackDisabled,
    EagerFallbackUnsupported,
}

#[derive(Debug, Clone, Copy)]
pub struct VmmSlabConfig {
    pub device_ordinal: i32,
    pub max_bytes: usize,
    pub initial_bytes: usize,
    /// Overrides the default 2 MiB floor, subject to device granularity.
    pub granularity_bytes: Option<usize>,
    pub zero_on_commit: bool,
    pub allow_fallback: bool,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct VmmSlabStats {
    pub reserved_bytes: usize,
    pub committed_bytes: usize,
    pub peak_committed_bytes: usize,
    pub commit_calls: u64,
    pub shrink_calls: u64,
    pub granules_committed: u64,
    pub granules_released: u64,
}

#[derive(Debug, Clone)]
pub enum VmmSlabError {
    InvalidConfig(String),
    Unsupported,
    ExceedsReservation {
        requested_bytes: usize,
        reserved_bytes: usize,
    },
    ArithmeticOverflow,
    BudgetDenied(String),
    Cuda(CudaError),
}
impl fmt::Display for VmmSlabError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidConfig(s) => write!(f, "invalid VMM config: {s}"),
            Self::Unsupported => f.write_str("VMM disabled or unsupported"),
            Self::ExceedsReservation {
                requested_bytes,
                reserved_bytes,
            } => write!(
                f,
                "requested {requested_bytes} bytes exceeds reservation of {reserved_bytes} bytes"
            ),
            Self::ArithmeticOverflow => f.write_str("VMM size overflow"),
            Self::BudgetDenied(s) => write!(f, "VMM budget denied: {s}"),
            Self::Cuda(e) => e.fmt(f),
        }
    }
}
impl std::error::Error for VmmSlabError {}
impl From<CudaError> for VmmSlabError {
    fn from(e: CudaError) -> Self {
        Self::Cuda(e)
    }
}
type SlabResult<T> = Result<T, VmmSlabError>;
type DriverResult<T> = Result<T, CudaError>;
type Handle = CUmemGenericAllocationHandle;

// Keep raw pointer operations inaccessible through the public slab API.
mod backend {
    use super::*;
    pub trait VmmOps {
        fn reserve(&mut self, bytes: usize, alignment: usize) -> DriverResult<CUdeviceptr>;
        fn free_va(&mut self, p: CUdeviceptr, n: usize) -> DriverResult<()>;
        fn create_granule(&mut self, n: usize) -> DriverResult<Handle>;
        fn release_granule(&mut self, h: Handle) -> DriverResult<()>;
        fn map(&mut self, p: CUdeviceptr, n: usize, h: Handle) -> DriverResult<()>;
        fn unmap(&mut self, p: CUdeviceptr, n: usize) -> DriverResult<()>;
        fn set_access(&mut self, p: CUdeviceptr, n: usize) -> DriverResult<()>;
        fn zero_range(
            &mut self,
            p: CUdeviceptr,
            n: usize,
            stream: Option<&CudaStream>,
        ) -> DriverResult<()>;
        fn eager_alloc(&mut self, n: usize) -> DriverResult<CUdeviceptr>;
        fn eager_free(&mut self);
    }
}
use backend::VmmOps;

pub struct CudaVmmOps {
    device: CUdevice,
    eager: Option<DeviceBuffer>,
    pending: Vec<CudaEvent>,
}

/// Drop completed pending items and keep not-ready ones in order. On error, the
/// failing item and every later item stay, along with earlier not-ready items.
fn retire_pending<T, E>(
    pending: &mut Vec<T>,
    mut is_complete: impl FnMut(&T) -> Result<bool, E>,
) -> Result<(), E> {
    let len = pending.len();
    let mut keep = vec![false; len];
    let mut error = None;
    for i in 0..len {
        match is_complete(&pending[i]) {
            Ok(true) => {}
            Ok(false) => keep[i] = true,
            Err(e) => {
                error = Some(e);
                keep[i..].fill(true);
                break;
            }
        }
    }
    if keep.iter().all(|&kept| kept) {
        return error.map_or(Ok(()), Err);
    }
    let mut write = 0;
    for (read, &kept) in keep.iter().enumerate() {
        if kept {
            if write != read {
                pending.swap(write, read);
            }
            write += 1;
        }
    }
    pending.truncate(write);
    error.map_or(Ok(()), Err)
}

impl CudaVmmOps {
    fn finish_zeroes(&mut self) -> DriverResult<()> {
        while let Some(event) = self.pending.last() {
            event.synchronize()?;
            self.pending.pop();
        }
        Ok(())
    }

    fn retire_completed_zeroes(&mut self) -> DriverResult<()> {
        retire_pending(&mut self.pending, CudaEvent::is_complete)
    }
}
impl VmmOps for CudaVmmOps {
    fn reserve(&mut self, n: usize, alignment: usize) -> DriverResult<CUdeviceptr> {
        let mut p = 0;
        check(
            unsafe { cuMemAddressReserve(&mut p, n, alignment, 0, 0) },
            "cuMemAddressReserve",
        )?;
        Ok(p)
    }
    fn free_va(&mut self, p: CUdeviceptr, n: usize) -> DriverResult<()> {
        check(unsafe { cuMemAddressFree(p, n) }, "cuMemAddressFree")
    }
    fn create_granule(&mut self, n: usize) -> DriverResult<Handle> {
        let mut h = 0;
        check(
            unsafe { cuMemCreate(&mut h, n, &allocation_prop(self.device), 0) },
            "cuMemCreate",
        )?;
        Ok(h)
    }
    fn release_granule(&mut self, h: Handle) -> DriverResult<()> {
        check(unsafe { cuMemRelease(h) }, "cuMemRelease")
    }
    fn map(&mut self, p: CUdeviceptr, n: usize, h: Handle) -> DriverResult<()> {
        check(unsafe { cuMemMap(p, n, 0, h, 0) }, "cuMemMap")
    }
    fn unmap(&mut self, p: CUdeviceptr, n: usize) -> DriverResult<()> {
        self.finish_zeroes()?;
        check(unsafe { cuMemUnmap(p, n) }, "cuMemUnmap")
    }
    fn set_access(&mut self, p: CUdeviceptr, n: usize) -> DriverResult<()> {
        let desc = CUmemAccessDesc {
            location: allocation_prop(self.device).location,
            flags: CU_MEM_ACCESS_FLAGS_PROT_READWRITE,
        };
        check(unsafe { cuMemSetAccess(p, n, &desc, 1) }, "cuMemSetAccess")
    }
    fn zero_range(
        &mut self,
        p: CUdeviceptr,
        n: usize,
        stream: Option<&CudaStream>,
    ) -> DriverResult<()> {
        if !self.pending.is_empty() {
            self.retire_completed_zeroes()?;
        }
        let event = stream.map(|_| CudaEvent::new()).transpose()?;
        check(
            unsafe { cuMemsetD8Async(p, 0, n, stream.map_or(ptr::null_mut(), CudaStream::raw)) },
            "cuMemsetD8Async",
        )?;
        if let (Some(s), Some(event)) = (stream, event) {
            if let Err(e) = event.record(s) {
                s.synchronize()?;
                return Err(e);
            }
            self.pending.push(event);
            Ok(())
        } else {
            CudaStream::synchronize_default()
        }
    }
    fn eager_alloc(&mut self, n: usize) -> DriverResult<CUdeviceptr> {
        let buffer = DeviceBuffer::alloc(n)?;
        let p = buffer.as_device_ptr();
        self.eager = Some(buffer);
        Ok(p)
    }
    fn eager_free(&mut self) {
        let _ = self.finish_zeroes();
        self.eager = None;
    }
}

fn aligned(n: usize, g: usize) -> SlabResult<usize> {
    n.checked_next_multiple_of(g)
        .ok_or(VmmSlabError::ArithmeticOverflow)
}

// Send is derived automatically. Only integer handles and owned Send resources
// move between threads. The caller must bind the context on the receiving thread.
pub struct VmmSlabCore<O: VmmOps> {
    ops: O,
    base: CUdeviceptr,
    config: VmmSlabConfig,
    granularity: usize,
    mode: VmmBackingMode,
    stats: VmmSlabStats,
    handles: Vec<Handle>,
    // A failed cuMemRelease still owns the handle, even after unmapping.
    unreleased: Vec<Handle>,
}
pub type VmmSlab = VmmSlabCore<CudaVmmOps>;

impl VmmSlab {
    pub fn new(
        device: &CudaDevice,
        config: VmmSlabConfig,
        stream: Option<&CudaStream>,
    ) -> SlabResult<Self> {
        let caps = if vmm_disabled_by_env() {
            // The kill switch must work even when querying VMM fails.
            VmmCapabilities {
                device_ordinal: device.ordinal,
                supported: false,
                recommended_granularity_bytes: DEFAULT_VMM_GRANULARITY_BYTES,
                disabled_by_env: true,
            }
        } else {
            VmmCapabilities::probe(device)?
        };
        Self::new_with_ops(
            CudaVmmOps {
                device: device.handle(),
                eager: None,
                pending: Vec::new(),
            },
            caps,
            config,
            stream,
        )
    }
}

impl<O: VmmOps> VmmSlabCore<O> {
    fn new_with_ops(
        mut ops: O,
        caps: VmmCapabilities,
        config: VmmSlabConfig,
        stream: Option<&CudaStream>,
    ) -> SlabResult<Self> {
        if config.device_ordinal != caps.device_ordinal
            || config.device_ordinal < 0
            || config.max_bytes == 0
            || config.initial_bytes > config.max_bytes
        {
            return Err(VmmSlabError::InvalidConfig(format!("{config:?}")));
        }
        let mode = if caps.disabled_by_env {
            VmmBackingMode::EagerFallbackDisabled
        } else if !caps.supported {
            VmmBackingMode::EagerFallbackUnsupported
        } else {
            VmmBackingMode::Vmm
        };
        let eager = mode != VmmBackingMode::Vmm;
        if eager && !config.allow_fallback {
            return Err(VmmSlabError::Unsupported);
        }
        let recommended = caps.recommended_granularity_bytes;
        let g = config
            .granularity_bytes
            .unwrap_or(DEFAULT_VMM_GRANULARITY_BYTES.max(recommended));
        if !g.is_power_of_two() || (!eager && (!recommended.is_power_of_two() || g < recommended)) {
            return Err(VmmSlabError::InvalidConfig(format!(
                "invalid granularity {g}, recommended {recommended}"
            )));
        }
        let reserved_bytes = if eager {
            config.max_bytes
        } else {
            aligned(config.max_bytes, g)?
        };
        let base = if eager {
            ops.eager_alloc(reserved_bytes)?
        } else {
            ops.reserve(reserved_bytes, g)?
        };
        let mut slab = Self {
            ops,
            base,
            config,
            granularity: g,
            mode,
            stats: VmmSlabStats {
                reserved_bytes,
                ..Default::default()
            },
            handles: Vec::new(),
            unreleased: Vec::new(),
        };
        if eager {
            if config.zero_on_commit {
                slab.ops.zero_range(base, reserved_bytes, stream)?;
            }
            slab.stats.committed_bytes = reserved_bytes;
            slab.stats.peak_committed_bytes = reserved_bytes;
        } else {
            slab.ensure_committed(config.initial_bytes, stream)?;
        }
        Ok(slab)
    }

    pub fn device_ptr(&self) -> CUdeviceptr {
        self.base
    }
    pub fn reserved_bytes(&self) -> usize {
        self.stats.reserved_bytes
    }
    pub fn committed_bytes(&self) -> usize {
        self.stats.committed_bytes
    }
    pub fn granularity_bytes(&self) -> usize {
        self.granularity
    }
    pub fn mode(&self) -> VmmBackingMode {
        self.mode
    }
    pub fn stats(&self) -> VmmSlabStats {
        self.stats
    }

    fn delta(&self, n: usize) -> SlabResult<usize> {
        // Padding at the end of the VA reservation is not extra logical capacity.
        if n > self.config.max_bytes {
            return Err(VmmSlabError::ExceedsReservation {
                requested_bytes: n,
                reserved_bytes: self.config.max_bytes,
            });
        }
        if n <= self.committed_bytes() {
            return Ok(0);
        }
        Ok(aligned(n, self.granularity)? - self.committed_bytes())
    }

    pub fn ensure_committed(
        &mut self,
        needed_bytes: usize,
        stream: Option<&CudaStream>,
    ) -> SlabResult<usize> {
        self.ensure_committed_guarded(
            needed_bytes,
            stream,
            |_| Ok::<_, std::convert::Infallible>(()),
            drop,
        )
    }
    pub fn ensure_committed_guarded<G, F, E>(
        &mut self,
        needed_bytes: usize,
        stream: Option<&CudaStream>,
        acquire: F,
        confirm: impl FnOnce(G),
    ) -> SlabResult<usize>
    where
        F: FnOnce(usize) -> Result<G, E>,
        E: fmt::Display,
    {
        grow_each(
            std::slice::from_mut(self),
            |_| needed_bytes,
            stream,
            acquire,
            confirm,
        )
    }

    fn release(&mut self, h: Handle) -> DriverResult<()> {
        if let Err(e) = self.ops.release_granule(h) {
            self.unreleased.push(h);
            return Err(e);
        }
        Ok(())
    }

    fn stage(&mut self, delta: usize, stream: Option<&CudaStream>) -> SlabResult<()> {
        let g = self.granularity;
        self.handles
            .try_reserve(delta / g)
            .map_err(|_| VmmSlabError::ArithmeticOverflow)?;
        for _ in 0..delta / g {
            let p = self
                .base
                .checked_add((self.handles.len() * g) as u64)
                .ok_or(VmmSlabError::ArithmeticOverflow)?;
            let h = self.ops.create_granule(g)?;
            if let Err(e) = self.ops.map(p, g, h) {
                self.release(h)?;
                return Err(e.into());
            }
            self.handles.push(h);
            self.ops.set_access(p, g)?;
            if self.config.zero_on_commit {
                self.ops.zero_range(p, g, stream)?;
            }
        }
        Ok(())
    }

    fn remove_tail(&mut self, keep: usize) -> SlabResult<()> {
        let g = self.granularity;
        let mut failure = None;
        while self.handles.len() > keep / g {
            let p = self.base + ((self.handles.len() - 1) * g) as u64;
            self.ops.unmap(p, g)?;
            let h = self.handles.pop().unwrap();
            if let Err(e) = self.release(h) {
                failure = Some(e);
            }
        }
        failure.map_or(Ok(()), |e| Err(e.into()))
    }

    // A driver error during rollback can leave unpublished mappings. Never
    // reuse those pages: access setup or initialization may be incomplete.
    fn finish_rollback(&mut self) -> SlabResult<()> {
        self.remove_tail(self.committed_bytes())?;
        while let Some(&h) = self.unreleased.last() {
            self.ops.release_granule(h)?;
            self.unreleased.pop();
        }
        Ok(())
    }

    pub fn shrink_to(&mut self, keep_bytes: usize) -> SlabResult<usize> {
        if self.mode != VmmBackingMode::Vmm || keep_bytes >= self.committed_bytes() {
            return Ok(0);
        }
        self.finish_rollback()?;
        let keep = aligned(keep_bytes, self.granularity)?;
        let result = self.remove_tail(keep);
        let remaining = self.handles.len() * self.granularity;
        let freed = self.committed_bytes() - remaining;
        if freed > 0 {
            self.stats.committed_bytes = remaining;
            self.stats.shrink_calls += 1;
            self.stats.granules_released += (freed / self.granularity) as u64;
        }
        result?;
        Ok(freed)
    }
}

impl<O: VmmOps> Drop for VmmSlabCore<O> {
    fn drop(&mut self) {
        if self.mode != VmmBackingMode::Vmm {
            self.ops.eager_free();
            return;
        }
        // Retry transient cleanup errors and keep attempting all remaining
        // handles on a terminal driver failure.
        if self.remove_tail(0).is_err() {
            while let Some(h) = self.handles.pop() {
                let p = self.base + (self.handles.len() * self.granularity) as u64;
                let _ = self.ops.unmap(p, self.granularity);
                let _ = self.release(h);
            }
        }
        for h in self.unreleased.drain(..) {
            let _ = self.ops.release_granule(h);
        }
        let _ = self.ops.free_va(self.base, self.stats.reserved_bytes);
    }
}

// The handle vector doubles as the undo log. Until publication, committed_bytes
// is the exact rollback boundary for each slab, even for heterogeneous groups.
// `needed(i)` is the byte target of slab `i`.
fn grow_each<O: VmmOps, G, E: fmt::Display>(
    slabs: &mut [VmmSlabCore<O>],
    needed: impl Fn(usize) -> usize,
    stream: Option<&CudaStream>,
    acquire: impl FnOnce(usize) -> Result<G, E>,
    confirm: impl FnOnce(G),
) -> SlabResult<usize> {
    let total = slabs.iter().enumerate().try_fold(0usize, |sum, (i, s)| {
        sum.checked_add(s.delta(needed(i))?)
            .ok_or(VmmSlabError::ArithmeticOverflow)
    })?;
    if total == 0 {
        return Ok(0);
    }
    let guard = acquire(total).map_err(|e| VmmSlabError::BudgetDenied(e.to_string()))?;
    for slab in slabs.iter_mut() {
        slab.finish_rollback()?;
    }
    for i in 0..slabs.len() {
        let s = &mut slabs[i];
        let delta = s.delta(needed(i))?;
        if delta == 0 {
            continue;
        }
        if let Err(mut error) = s.stage(delta, stream) {
            for prior in slabs[..=i].iter_mut().rev() {
                if let Err(e) = prior.finish_rollback().or_else(|_| prior.finish_rollback()) {
                    error = e;
                }
            }
            return Err(error);
        }
    }
    for s in slabs {
        if s.mode != VmmBackingMode::Vmm {
            continue;
        }
        let bytes = s.handles.len() * s.granularity;
        if bytes > s.committed_bytes() {
            s.stats.granules_committed += ((bytes - s.committed_bytes()) / s.granularity) as u64;
            s.stats.committed_bytes = bytes;
            s.stats.peak_committed_bytes = s.stats.peak_committed_bytes.max(bytes);
            s.stats.commit_calls += 1;
        }
    }
    confirm(guard);
    Ok(total)
}

pub struct VmmSlabGroupCore<O: VmmOps> {
    slabs: Vec<VmmSlabCore<O>>,
}
pub type VmmSlabGroup = VmmSlabGroupCore<CudaVmmOps>;
impl<O: VmmOps> VmmSlabGroupCore<O> {
    pub fn new(slabs: Vec<VmmSlabCore<O>>) -> Self {
        Self { slabs }
    }
    pub fn len(&self) -> usize {
        self.slabs.len()
    }
    pub fn is_empty(&self) -> bool {
        self.slabs.is_empty()
    }
    pub fn slab(&self, i: usize) -> Option<&VmmSlabCore<O>> {
        self.slabs.get(i)
    }
    pub fn device_ptrs(&self) -> Vec<CUdeviceptr> {
        self.slabs.iter().map(VmmSlabCore::device_ptr).collect()
    }
    /// Sum per-slab counters, including the sum of individual high-water marks.
    pub fn stats(&self) -> VmmSlabStats {
        let mut sum = VmmSlabStats::default();
        for slab in &self.slabs {
            let s = slab.stats();
            sum.reserved_bytes += s.reserved_bytes;
            sum.committed_bytes += s.committed_bytes;
            sum.peak_committed_bytes += s.peak_committed_bytes;
            sum.commit_calls += s.commit_calls;
            sum.shrink_calls += s.shrink_calls;
            sum.granules_committed += s.granules_committed;
            sum.granules_released += s.granules_released;
        }
        sum
    }
    pub fn ensure_all_committed(
        &mut self,
        needed_bytes_per_slab: usize,
        stream: Option<&CudaStream>,
    ) -> SlabResult<usize> {
        self.ensure_all_committed_guarded(
            needed_bytes_per_slab,
            stream,
            |_| Ok::<_, std::convert::Infallible>(()),
            drop,
        )
    }
    pub fn ensure_all_committed_guarded<G, F, E>(
        &mut self,
        needed_bytes_per_slab: usize,
        stream: Option<&CudaStream>,
        acquire: F,
        confirm: impl FnOnce(G),
    ) -> SlabResult<usize>
    where
        F: FnOnce(usize) -> Result<G, E>,
        E: fmt::Display,
    {
        grow_each(
            &mut self.slabs,
            |_| needed_bytes_per_slab,
            stream,
            acquire,
            confirm,
        )
    }
    fn check_slab_count(&self, given: usize) -> SlabResult<()> {
        if given != self.slabs.len() {
            return Err(VmmSlabError::InvalidConfig(format!(
                "{given} byte counts for a group of {} slabs",
                self.slabs.len()
            )));
        }
        Ok(())
    }
    /// Like [`Self::ensure_all_committed`], with a separate byte target per slab.
    pub fn ensure_each_committed(
        &mut self,
        needed_bytes_per_slab: &[usize],
        stream: Option<&CudaStream>,
    ) -> SlabResult<usize> {
        self.ensure_each_committed_guarded(
            needed_bytes_per_slab,
            stream,
            |_| Ok::<_, std::convert::Infallible>(()),
            drop,
        )
    }
    /// Grows every slab to its own target, or none of them. `acquire` admits the summed
    /// growth and is skipped when there is none; `confirm` runs once all slabs succeed.
    pub fn ensure_each_committed_guarded<G, F, E>(
        &mut self,
        needed_bytes_per_slab: &[usize],
        stream: Option<&CudaStream>,
        acquire: F,
        confirm: impl FnOnce(G),
    ) -> SlabResult<usize>
    where
        F: FnOnce(usize) -> Result<G, E>,
        E: fmt::Display,
    {
        self.check_slab_count(needed_bytes_per_slab.len())?;
        grow_each(
            &mut self.slabs,
            |i| needed_bytes_per_slab[i],
            stream,
            acquire,
            confirm,
        )
    }
    pub fn shrink_all_to(&mut self, keep_bytes_per_slab: usize) -> SlabResult<usize> {
        self.slabs.iter_mut().try_fold(0usize, |sum, s| {
            sum.checked_add(s.shrink_to(keep_bytes_per_slab)?)
                .ok_or(VmmSlabError::ArithmeticOverflow)
        })
    }
    /// Shrinks every slab to its own size. Slabs before a failing one stay shrunk, as in
    /// [`Self::shrink_all_to`]; compare [`Self::stats`] to see what was released.
    pub fn shrink_each_to(&mut self, keep_bytes_per_slab: &[usize]) -> SlabResult<usize> {
        self.check_slab_count(keep_bytes_per_slab.len())?;
        self.slabs
            .iter_mut()
            .zip(keep_bytes_per_slab)
            .try_fold(0usize, |sum, (s, &keep)| {
                sum.checked_add(s.shrink_to(keep)?)
                    .ok_or(VmmSlabError::ArithmeticOverflow)
            })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::{
        cell::Cell,
        collections::{BTreeMap, BTreeSet},
        mem::{align_of, size_of},
    };

    const G: usize = DEFAULT_VMM_GRANULARITY_BYTES;
    const CAPS: VmmCapabilities = VmmCapabilities {
        device_ordinal: 0,
        supported: true,
        recommended_granularity_bytes: G,
        disabled_by_env: false,
    };
    const CONFIG: VmmSlabConfig = VmmSlabConfig {
        device_ordinal: 0,
        max_bytes: 5 * G,
        initial_bytes: 0,
        granularity_bytes: None,
        zero_on_commit: true,
        allow_fallback: false,
    };

    #[derive(Default)]
    struct MockVmmOps {
        base: u64,
        reserved: usize,
        eager: bool,
        next: u64,
        live: BTreeSet<Handle>,
        mapped: BTreeMap<u64, Handle>,
        calls: Vec<(&'static str, u64)>,
        fault: Option<(&'static str, usize)>,
    }
    impl MockVmmOps {
        fn call(&mut self, op: &'static str, id: u64) -> DriverResult<()> {
            self.calls.push((op, id));
            if let Some((target, left)) = &mut self.fault {
                if *target == op {
                    *left -= 1;
                    if *left == 0 {
                        self.fault = None;
                        return Err(CudaError {
                            code: 2,
                            name: "CUDA_ERROR_OUT_OF_MEMORY".into(),
                            message: "injected".into(),
                            op,
                        });
                    }
                }
            }
            Ok(())
        }
    }
    impl Drop for MockVmmOps {
        fn drop(&mut self) {
            if !std::thread::panicking() {
                assert!(
                    self.live.is_empty()
                        && self.mapped.is_empty()
                        && !self.eager
                        && self.reserved == 0
                );
            }
        }
    }
    impl VmmOps for MockVmmOps {
        fn reserve(&mut self, n: usize, g: usize) -> DriverResult<u64> {
            self.call("reserve", self.base)?;
            assert_eq!(n % g, 0);
            self.reserved = n;
            Ok(self.base)
        }
        fn free_va(&mut self, p: u64, n: usize) -> DriverResult<()> {
            assert!(self.mapped.is_empty() && self.live.is_empty());
            assert_eq!((p, n), (self.base, self.reserved));
            self.reserved = 0;
            self.call("free", p)
        }
        fn create_granule(&mut self, n: usize) -> DriverResult<Handle> {
            assert_eq!(n, G);
            self.next += 1;
            self.call("create", self.next)?;
            assert!(self.live.insert(self.next));
            Ok(self.next)
        }
        fn release_granule(&mut self, h: Handle) -> DriverResult<()> {
            self.call("release", h)?;
            assert!(!self.mapped.values().any(|&v| v == h));
            assert!(self.live.remove(&h));
            Ok(())
        }
        fn map(&mut self, p: u64, n: usize, h: Handle) -> DriverResult<()> {
            self.call("map", p)?;
            assert!(self.live.contains(&h));
            assert_eq!(p, self.base + (self.mapped.len() * n) as u64);
            assert!((self.mapped.len() + 1) * n <= self.reserved);
            assert!(self.mapped.insert(p, h).is_none());
            Ok(())
        }
        fn unmap(&mut self, p: u64, _: usize) -> DriverResult<()> {
            self.call("unmap", p)?;
            assert_eq!(self.mapped.pop_last().unwrap().0, p);
            Ok(())
        }
        fn set_access(&mut self, p: u64, _: usize) -> DriverResult<()> {
            assert!(self.mapped.contains_key(&p));
            self.call("access", p)
        }
        fn zero_range(&mut self, p: u64, _: usize, _: Option<&CudaStream>) -> DriverResult<()> {
            assert!(self.eager || self.mapped.contains_key(&p));
            self.call("zero", p)
        }
        fn eager_alloc(&mut self, _: usize) -> DriverResult<u64> {
            self.call("eager", self.base)?;
            self.eager = true;
            Ok(self.base)
        }
        fn eager_free(&mut self) {
            assert!(self.eager);
            self.eager = false;
        }
    }

    type MockSlab = VmmSlabCore<MockVmmOps>;
    fn mock(base: u64, caps: VmmCapabilities, config: VmmSlabConfig) -> SlabResult<MockSlab> {
        let mut ops = MockVmmOps::default();
        ops.base = base;
        MockSlab::new_with_ops(ops, caps, config, None)
    }
    fn slab(initial_bytes: usize) -> MockSlab {
        mock(
            0x10000000,
            CAPS,
            VmmSlabConfig {
                initial_bytes,
                ..CONFIG
            },
        )
        .unwrap()
    }

    #[test]
    fn abi_layout() {
        fn layout<T>() -> (usize, usize) {
            (size_of::<T>(), align_of::<T>())
        }
        assert_eq!(layout::<CUmemLocation>(), (8, 4));
        assert_eq!(layout::<CUmemAllocationPropAllocFlags>(), (8, 2));
        assert_eq!(layout::<CUmemAllocationProp>(), (32, 8));
        assert_eq!(layout::<CUmemAccessDesc>(), (12, 4));
        fn send<T: Send>() {}
        send::<VmmSlab>();
        send::<VmmSlabGroup>();
    }
    #[test]
    fn env_parsing() {
        for s in ["1", "true", " YES ", "On", " TrUe\n"] {
            assert!(parse_vmm_disabled_env(Some(s)))
        }
        for s in [
            None,
            Some("0"),
            Some("false"),
            Some(""),
            Some("off"),
            Some("2"),
        ] {
            assert!(!parse_vmm_disabled_env(s))
        }
    }
    #[test]
    fn shrink_env_parsing() {
        assert_eq!(BARE_VMM_SHRINK_ENV, "BARE_VMM_SHRINK");
        for s in ["1", "true", " YES ", "On", " TrUe\n"] {
            assert!(parse_vmm_shrink_env(Some(s)))
        }
        for s in [
            None,
            Some("0"),
            Some("false"),
            Some(""),
            Some("off"),
            Some("no"),
            Some("2"),
        ] {
            assert!(!parse_vmm_shrink_env(s))
        }
    }
    #[test]
    fn rounding_and_bounds() {
        let mut s = slab(0);
        assert_eq!(s.ensure_committed(0, None).unwrap(), 0);
        assert_eq!(s.ensure_committed(1, None).unwrap(), G);
        assert_eq!(s.ensure_committed(2 * G + 1, None).unwrap(), 2 * G);
        assert!(matches!(
            s.ensure_committed(5 * G + 1, None),
            Err(VmmSlabError::ExceedsReservation { .. })
        ));
        for g in [0, 3, G - 1] {
            assert!(matches!(
                mock(
                    0,
                    CAPS,
                    VmmSlabConfig {
                        granularity_bytes: Some(g),
                        ..CONFIG
                    }
                ),
                Err(VmmSlabError::InvalidConfig(_))
            ));
        }
        assert!(matches!(
            mock(
                0,
                CAPS,
                VmmSlabConfig {
                    max_bytes: usize::MAX,
                    ..CONFIG
                }
            ),
            Err(VmmSlabError::ArithmeticOverflow)
        ));
        let mut odd = mock(
            0,
            CAPS,
            VmmSlabConfig {
                max_bytes: G + 1,
                ..CONFIG
            },
        )
        .unwrap();
        assert_eq!(odd.reserved_bytes(), 2 * G);
        assert_eq!(odd.ensure_committed(G + 1, None).unwrap(), 2 * G);
        assert!(odd.ensure_committed(G + 2, None).is_err());
    }
    #[test]
    fn fast_path() {
        let mut s = slab(1);
        let before = s.stats();
        s.ops.calls.clear();
        assert_eq!(
            s.ensure_committed_guarded(G, None, |_| -> Result<(), &str> { panic!() }, |_| panic!())
                .unwrap(),
            0
        );
        assert_eq!(s.stats(), before);
        assert!(s.ops.calls.is_empty());
    }
    struct Guard<'a>(&'a Cell<bool>);
    impl Drop for Guard<'_> {
        fn drop(&mut self) {
            self.0.set(true)
        }
    }

    fn rollback(op: &'static str) {
        let mut s = slab(G);
        let before = s.stats();
        let live = s.ops.live.clone();
        let mapped = s.ops.mapped.clone();
        s.ops.fault = Some((op, 3));
        let dropped = Cell::new(false);
        let result = s.ensure_committed_guarded(
            3 * G + 1,
            None,
            |n| {
                assert_eq!(n, 3 * G);
                Ok::<_, &str>(Guard(&dropped))
            },
            |_| panic!("confirmed on failure"),
        );
        assert!(matches!(result,Err(VmmSlabError::Cuda(e)) if e.op==op));
        assert!(dropped.get());
        assert_eq!(s.stats(), before);
        assert_eq!(s.ops.live, live);
        assert_eq!(s.ops.mapped, mapped);
        assert_eq!(s.ensure_committed(4 * G, None).unwrap(), 3 * G);
    }
    #[test]
    fn create_rollback() {
        rollback("create")
    }
    #[test]
    fn map_rollback() {
        rollback("map")
    }
    #[test]
    fn access_rollback() {
        rollback("access")
    }
    #[test]
    fn zero_rollback() {
        rollback("zero")
    }

    #[test]
    fn budget_denied() {
        let mut s = slab(0);
        let before = s.stats();
        s.ops.calls.clear();
        assert!(
            matches!(s.ensure_committed_guarded(1,None,|_|Err::<(),_>("full"),|_|panic!()),Err(VmmSlabError::BudgetDenied(msg)) if msg=="full")
        );
        assert_eq!(s.stats(), before);
        assert!(s.ops.calls.is_empty());
    }
    #[test]
    fn shrink_and_regrow() {
        let mut s = slab(4 * G);
        let p = s.device_ptr();
        let addresses: Vec<_> = s.ops.mapped.keys().copied().collect();
        assert_eq!(s.shrink_to(1).unwrap(), 3 * G);
        assert_eq!(s.stats().granules_released, 3);
        assert_eq!(s.stats().peak_committed_bytes, 4 * G);
        assert_eq!(s.ensure_committed(4 * G, None).unwrap(), 3 * G);
        assert_eq!(s.device_ptr(), p);
        assert_eq!(s.ops.mapped.keys().copied().collect::<Vec<_>>(), addresses);
        assert_eq!(s.shrink_to(0).unwrap(), 4 * G);
        assert!(s.ops.live.is_empty());
    }
    #[test]
    fn rollback_retries_transient_unmap_failure() {
        let mut a = slab(G);
        let mut b = mock(0x20000000, CAPS, CONFIG).unwrap();
        a.ops.fault = Some(("unmap", 1));
        b.ops.fault = Some(("map", 2));
        let mut group = VmmSlabGroupCore::new(vec![a, b]);
        let before = group.stats();
        assert!(group.ensure_all_committed(3 * G, None).is_err());
        assert_eq!(group.stats(), before);
        assert_eq!(group.slabs[0].ops.live.len(), 1);
        assert!(group.slabs[1].ops.live.is_empty());
        assert_eq!(group.ensure_all_committed(2 * G, None).unwrap(), 3 * G);
    }
    #[test]
    fn zeroing_can_be_disabled() {
        let s = mock(
            0,
            CAPS,
            VmmSlabConfig {
                initial_bytes: G,
                zero_on_commit: false,
                ..CONFIG
            },
        )
        .unwrap();
        assert!(!s.ops.calls.iter().any(|&(op, _)| op == "zero"));
    }
    #[test]
    fn group_rollback() {
        let mut b = mock(0x20000000, CAPS, CONFIG).unwrap();
        b.ops.fault = Some(("access", 2));
        let mut group = VmmSlabGroupCore::new(vec![slab(G), b]);
        let before = group.stats();
        let ptrs = group.device_ptrs();
        let dropped = Cell::new(false);
        assert!(group
            .ensure_all_committed_guarded(
                2 * G + 1,
                None,
                |n| {
                    assert_eq!(n, 5 * G);
                    Ok::<_, &str>(Guard(&dropped))
                },
                |_| panic!()
            )
            .is_err());
        assert!(dropped.get());
        assert_eq!(group.stats(), before);
        for (i, count) in [1, 0].into_iter().enumerate() {
            let s = group.slab(i).unwrap();
            assert_eq!(s.committed_bytes(), count * G);
            assert_eq!(s.ops.live.len(), count);
            assert_eq!(s.ops.mapped.len(), count);
        }
        let mut confirmed = 0;
        assert_eq!(
            group
                .ensure_all_committed_guarded(3 * G, None, Ok::<_, &str>, |n| confirmed = n)
                .unwrap(),
            5 * G
        );
        assert_eq!(confirmed, 5 * G);
        assert_eq!(group.shrink_all_to(1).unwrap(), 4 * G);
        assert_eq!(group.device_ptrs(), ptrs);
    }
    fn group3() -> VmmSlabGroupCore<MockVmmOps> {
        VmmSlabGroupCore::new(
            [0x10000000, 0x20000000, 0x30000000]
                .map(|base| mock(base, CAPS, CONFIG).unwrap())
                .into(),
        )
    }
    fn committed(group: &VmmSlabGroupCore<MockVmmOps>) -> Vec<usize> {
        group.slabs.iter().map(|s| s.committed_bytes() / G).collect()
    }
    #[test]
    fn group_each_grows_and_shrinks_heterogeneously() {
        let mut group = group3();
        let ptrs = group.device_ptrs();
        let mut confirmed = 0;
        let grown = group.ensure_each_committed_guarded(
            &[2 * G, 0, 1],
            None,
            Ok::<_, &str>,
            |n| confirmed = n,
        );
        assert_eq!(grown.unwrap(), 3 * G);
        assert_eq!(confirmed, 3 * G);
        assert_eq!(committed(&group), [2, 0, 1]);
        assert_eq!(group.slabs[1].stats().commit_calls, 0);

        // Smaller targets neither shrink a slab nor offset another's growth.
        assert_eq!(group.ensure_each_committed(&[G, G, G], None).unwrap(), G);
        assert_eq!(committed(&group), [2, 1, 1]);
        for s in &mut group.slabs {
            s.ops.calls.clear();
        }
        let covered = group.ensure_each_committed_guarded(
            &[2 * G, 0, G],
            None,
            |_| -> Result<(), &str> { panic!("acquired without growth") },
            |_| panic!("confirmed without growth"),
        );
        assert_eq!(covered.unwrap(), 0);
        assert!(group.slabs.iter().all(|s| s.ops.calls.is_empty()));

        assert_eq!(group.shrink_each_to(&[1, 0, 5 * G]).unwrap(), 2 * G);
        assert_eq!(committed(&group), [1, 0, 1]);
        assert_eq!(group.device_ptrs(), ptrs);
    }
    #[test]
    fn group_each_rejects_bad_targets_before_acquiring() {
        let mut group = group3();
        for needed in [&[][..], &[G, G], &[G; 4]] {
            let result = group.ensure_each_committed_guarded(
                needed,
                None,
                |_| -> Result<(), &str> { panic!("acquired") },
                |_| panic!("confirmed"),
            );
            assert!(matches!(result, Err(VmmSlabError::InvalidConfig(_))));
            assert!(matches!(
                group.shrink_each_to(needed),
                Err(VmmSlabError::InvalidConfig(_))
            ));
        }
        assert!(matches!(
            group.ensure_each_committed(&[G, G, 5 * G + 1], None),
            Err(VmmSlabError::ExceedsReservation { .. })
        ));
        assert!(matches!(
            group.ensure_each_committed_guarded(&[G, 0, 0], None, |_| Err::<(), _>("full"), drop),
            Err(VmmSlabError::BudgetDenied(_))
        ));
        assert_eq!(committed(&group), [0, 0, 0]);
    }
    #[test]
    fn group_each_rolls_back_earlier_slabs() {
        for op in ["create", "map", "access", "zero"] {
            let mut group = group3();
            group.ensure_each_committed(&[G, 0, 0], None).unwrap();
            let before = group.stats();
            group.slabs[2].ops.fault = Some((op, 2));
            let dropped = Cell::new(false);
            let result = group.ensure_each_committed_guarded(
                &[3 * G, G, 2 * G],
                None,
                |n| {
                    assert_eq!(n, 5 * G);
                    Ok::<_, &str>(Guard(&dropped))
                },
                |_| panic!("confirmed on failure"),
            );
            assert!(matches!(result, Err(VmmSlabError::Cuda(e)) if e.op == op));
            assert!(dropped.get());
            assert_eq!(group.stats(), before);
            for (s, count) in group.slabs.iter().zip([1, 0, 0]) {
                assert_eq!(s.ops.live.len(), count);
                assert_eq!(s.ops.mapped.len(), count);
            }
            let grown = group.ensure_each_committed(&[3 * G, G, 2 * G], None);
            assert_eq!(grown.unwrap(), 5 * G);
        }
    }
    #[test]
    fn eager_fallback() {
        for (caps, mode) in [
            (
                VmmCapabilities {
                    disabled_by_env: true,
                    ..CAPS
                },
                VmmBackingMode::EagerFallbackDisabled,
            ),
            (
                VmmCapabilities {
                    supported: false,
                    ..CAPS
                },
                VmmBackingMode::EagerFallbackUnsupported,
            ),
        ] {
            assert!(matches!(
                mock(0, caps, CONFIG),
                Err(VmmSlabError::Unsupported)
            ));
            let mut s = mock(
                0,
                caps,
                VmmSlabConfig {
                    max_bytes: 123,
                    allow_fallback: true,
                    ..CONFIG
                },
            )
            .unwrap();
            assert_eq!(s.mode(), mode);
            assert_eq!((s.reserved_bytes(), s.committed_bytes()), (123, 123));
            assert_eq!(s.ensure_committed(123, None).unwrap(), 0);
            assert!(s.ensure_committed(124, None).is_err());
            assert_eq!(s.shrink_to(0).unwrap(), 0);
            assert_eq!(s.ops.calls, [("eager", 0), ("zero", 0)]);
        }
    }

    use crate::{
        copy_from_device_sync, copy_to_device_sync, CudaContext, CudaGraphExec, CudaModule,
        SMOKE_CUBIN,
    };

    fn gpu_slab() -> (CudaContext, VmmSlab) {
        let device = CudaDevice::get(0).unwrap();
        let ctx = CudaContext::primary(&device).unwrap();
        ctx.set_current().unwrap();
        let slab = VmmSlab::new(&device, CONFIG, None).unwrap();
        assert_eq!(slab.mode(), VmmBackingMode::Vmm);
        assert_eq!(slab.granularity_bytes(), G);
        (ctx, slab)
    }
    #[test]
    #[ignore]
    fn vmm_gpu_demand_commit_roundtrip() {
        let (_ctx, mut s) = gpu_slab();
        let p = s.device_ptr();
        assert_eq!(s.ensure_committed(1, None).unwrap(), G);
        let sentinel = vec![0xa5; G];
        copy_to_device_sync(p, &sentinel).unwrap();
        let mut data = vec![0; 3 * G];
        copy_from_device_sync(&mut data[..G], p).unwrap();
        assert_eq!(&data[..G], sentinel);
        let stream = CudaStream::new_non_blocking().unwrap();
        for round in 0..2 {
            assert_eq!(s.ensure_committed(3 * G, Some(&stream)).unwrap(), 2 * G);
            stream.synchronize().unwrap();
            assert_eq!(p, s.device_ptr());
            copy_from_device_sync(&mut data, p).unwrap();
            assert_eq!(&data[..G], sentinel);
            assert!(data[G..].iter().all(|&b| b == 0));
            if round == 0 {
                copy_to_device_sync(p + G as u64, &sentinel).unwrap();
                CudaStream::synchronize_default().unwrap();
                assert_eq!(s.shrink_to(G).unwrap(), 2 * G);
                assert_eq!(p, s.device_ptr());
            }
        }
    }

    #[test]
    #[ignore]
    fn vmm_gpu_cuda_graph_pointer_stability() {
        let (_ctx, mut s) = gpu_slab();
        let stream = CudaStream::new_non_blocking().unwrap();
        let module = CudaModule::from_cubin(SMOKE_CUBIN).unwrap();
        let copy = module.function("mem_copy_u64").unwrap();
        s.ensure_committed(G, None).unwrap();
        let p = s.device_ptr();
        let mut src = p;
        let mut dst = p + (2 * G) as u64;
        let mut count = (G / 8) as u64;
        let mut args = [
            ptr::from_mut(&mut src).cast(),
            ptr::from_mut(&mut dst).cast(),
            ptr::from_mut(&mut count).cast(),
        ];
        // Capture stores the kernel arguments without executing the kernel. The
        // destination is reserved now and mapped before the first graph launch.
        let graph = CudaGraphExec::capture(&stream, || unsafe {
            copy.launch((128, 1, 1), (256, 1, 1), 0, &stream, &mut args)
        })
        .unwrap();
        for seed in [17u8, 89] {
            let input: Vec<_> = (0..G).map(|i| (i as u8).wrapping_add(seed)).collect();
            copy_to_device_sync(p, &input).unwrap();
            CudaStream::synchronize_default().unwrap();
            s.ensure_committed(3 * G, Some(&stream)).unwrap();
            assert_eq!(p, s.device_ptr());
            graph.launch(&stream).unwrap();
            stream.synchronize().unwrap();
            let mut output = vec![0; G];
            copy_from_device_sync(&mut output, dst).unwrap();
            assert!(output == input);
            s.shrink_to(G).unwrap();
        }
    }

    #[test]
    fn retire_pending_drops_completed() {
        let mut pending = vec![1, 2, 3, 4];
        retire_pending(&mut pending, |n| Ok::<_, &str>(*n % 2 == 0)).unwrap();
        assert_eq!(pending, vec![1, 3]);
    }

    #[test]
    fn retire_pending_keeps_not_ready_in_order() {
        let mut pending = vec![1, 2, 3, 4];
        let ready = Cell::new(false);
        retire_pending(&mut pending, |_| Ok::<_, ()>(ready.get())).unwrap();
        assert_eq!(pending, vec![1, 2, 3, 4]);
        ready.set(true);
        retire_pending(&mut pending, |n| Ok::<_, ()>(*n >= 3)).unwrap();
        assert_eq!(pending, vec![1, 2]);
        retire_pending(&mut pending, |_| Ok::<_, ()>(true)).unwrap();
        assert!(pending.is_empty());
    }

    #[test]
    fn retire_pending_propagates_errors_without_dropping_unretired() {
        let mut pending = vec![1, 2, 3, 4];
        let err = retire_pending(&mut pending, |n| match *n {
            1 => Ok(true),
            3 => Err("boom"),
            _ => Ok(false),
        });
        assert_eq!(err, Err("boom"));
        assert_eq!(pending, vec![2, 3, 4]);
    }

    #[test]
    fn retire_pending_bounds_grow_only_workload() {
        let mut pending: Vec<u32> = Vec::new();
        let mut peak = 0usize;
        let mut ready_before = 0u32;
        for step in 0..64u32 {
            ready_before = step.saturating_sub(2);
            retire_pending(&mut pending, |id| Ok::<_, ()>(*id < ready_before)).unwrap();
            pending.push(step);
            peak = peak.max(pending.len());
        }
        assert!(peak <= 3, "peak pending {peak}");
        assert!(pending.iter().all(|&id| id >= ready_before));
        assert!(pending.len() <= 3);
    }
}
