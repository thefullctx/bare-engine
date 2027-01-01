// Kernel launch wrappers take one Rust argument per CUDA kernel parameter so call sites
// read like the kernel signatures they launch; bundling them into structs would only
// move the same list elsewhere.
#![allow(clippy::too_many_arguments)]

pub mod dflash2_kernels;
pub mod dspark_kernels;
pub mod ffi;
pub mod vmm;
pub mod fp8_kernels;
pub mod kernels;
pub mod lora_kernels;
pub mod muse_glimmer_kernels;
pub mod nemochonk_kernels;
pub mod pca_head;
pub mod qwen4_kernels;
pub mod qwen_kernels;
pub mod qwen35_kernels;
pub mod vision_kernels;
pub mod muse_glimmer_vision_kernels;

use std::ffi::{c_char, c_int, c_uint, c_void, CStr, CString};
use std::fmt;
use std::marker::PhantomData;
use std::ptr;
use std::sync::OnceLock;

use ffi::*;

pub const SMOKE_CUBIN: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/smoke.cubin"));

#[derive(Debug, Clone)]
pub struct CudaError {
    pub code: CUresult,
    pub name: String,
    pub message: String,
    pub op: &'static str,
}

impl fmt::Display for CudaError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "CUDA error during {} ({}): {} - {}",
            self.op, self.code, self.name, self.message
        )
    }
}

impl std::error::Error for CudaError {}

pub fn check(code: CUresult, op: &'static str) -> Result<(), CudaError> {
    if code == CUDA_SUCCESS {
        return Ok(());
    }
    let name = unsafe {
        let mut ptr: *const c_char = ptr::null();
        if cuGetErrorName(code, &mut ptr) == CUDA_SUCCESS && !ptr.is_null() {
            CStr::from_ptr(ptr).to_string_lossy().into_owned()
        } else {
            format!("CUresult({code})")
        }
    };
    let message = unsafe {
        let mut ptr: *const c_char = ptr::null();
        if cuGetErrorString(code, &mut ptr) == CUDA_SUCCESS && !ptr.is_null() {
            CStr::from_ptr(ptr).to_string_lossy().into_owned()
        } else {
            String::from("unknown CUDA driver error")
        }
    };
    Err(CudaError {
        code,
        name,
        message,
        op,
    })
}

static CUDA_INIT: OnceLock<Result<(), CudaError>> = OnceLock::new();

pub fn init() -> Result<(), CudaError> {
    CUDA_INIT
        .get_or_init(|| check(unsafe { cuInit(0) }, "cuInit"))
        .clone()
}

pub fn driver_version() -> Result<i32, CudaError> {
    init()?;
    let mut ver: c_int = 0;
    check(
        unsafe { cuDriverGetVersion(&mut ver) },
        "cuDriverGetVersion",
    )?;
    Ok(ver)
}

#[derive(Debug, Clone)]
pub struct DeviceInfo {
    pub ordinal: i32,
    pub name: String,
    pub compute_major: i32,
    pub compute_minor: i32,
    pub sm_count: i32,
    pub l2_cache_bytes: i32,
    pub total_mem_bytes: usize,
    pub unified_addressing: bool,
    pub managed_memory: bool,
    pub concurrent_managed_access: bool,
    pub integrated: bool,
    pub driver_version: i32,
}

pub struct CudaDevice {
    handle: CUdevice,
    ordinal: i32,
}

impl CudaDevice {
    pub fn count() -> Result<i32, CudaError> {
        init()?;
        let mut count: c_int = 0;
        check(unsafe { cuDeviceGetCount(&mut count) }, "cuDeviceGetCount")?;
        Ok(count)
    }

    pub fn get(ordinal: i32) -> Result<Self, CudaError> {
        init()?;
        let mut dev: CUdevice = 0;
        check(unsafe { cuDeviceGet(&mut dev, ordinal) }, "cuDeviceGet")?;
        Ok(Self {
            handle: dev,
            ordinal,
        })
    }

    pub fn handle(&self) -> CUdevice {
        self.handle
    }

    pub fn attribute(&self, attrib: c_int) -> Result<i32, CudaError> {
        let mut val: c_int = 0;
        check(
            unsafe { cuDeviceGetAttribute(&mut val, attrib, self.handle) },
            "cuDeviceGetAttribute",
        )?;
        Ok(val)
    }

    pub fn supports_vmm(&self) -> Result<bool, CudaError> {
        Ok(self.attribute(CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED)? != 0)
    }

    pub fn vmm_granularity_bytes(&self) -> Result<usize, CudaError> {
        let prop = vmm::allocation_prop(self.handle());
        let mut bytes = 0;
        check(
            unsafe {
                cuMemGetAllocationGranularity(
                    &mut bytes,
                    &prop,
                    CU_MEM_ALLOC_GRANULARITY_RECOMMENDED,
                )
            },
            "cuMemGetAllocationGranularity",
        )?;
        if !bytes.is_power_of_two() {
            return Err(CudaError {
                code: 1,
                name: "CUDA_ERROR_INVALID_VALUE".into(),
                message: format!("invalid VMM granularity {bytes}"),
                op: "cuMemGetAllocationGranularity",
            });
        }
        Ok(bytes)
    }

    pub fn info(&self) -> Result<DeviceInfo, CudaError> {
        let mut name_buf = [0u8; 256];
        check(
            unsafe {
                cuDeviceGetName(
                    name_buf.as_mut_ptr() as *mut c_char,
                    name_buf.len() as c_int,
                    self.handle,
                )
            },
            "cuDeviceGetName",
        )?;
        let name = unsafe { CStr::from_ptr(name_buf.as_ptr() as *const c_char) }
            .to_string_lossy()
            .into_owned();

        let mut total_mem_bytes: usize = 0;
        check(
            unsafe { cuDeviceTotalMem_v2(&mut total_mem_bytes, self.handle) },
            "cuDeviceTotalMem_v2",
        )?;

        Ok(DeviceInfo {
            ordinal: self.ordinal,
            name,
            compute_major: self.attribute(CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR)?,
            compute_minor: self.attribute(CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR)?,
            sm_count: self.attribute(CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT)?,
            l2_cache_bytes: self.attribute(CU_DEVICE_ATTRIBUTE_L2_CACHE_SIZE)?,
            total_mem_bytes,
            unified_addressing: self.attribute(CU_DEVICE_ATTRIBUTE_UNIFIED_ADDRESSING)? != 0,
            managed_memory: self.attribute(CU_DEVICE_ATTRIBUTE_MANAGED_MEMORY)? != 0,
            concurrent_managed_access: self
                .attribute(CU_DEVICE_ATTRIBUTE_CONCURRENT_MANAGED_ACCESS)?
                != 0,
            integrated: self.attribute(CU_DEVICE_ATTRIBUTE_INTEGRATED)? != 0,
            driver_version: driver_version()?,
        })
    }
}

pub struct CudaContext {
    device: CUdevice,
    ctx: CUcontext,
}

// SAFETY: `CudaContext` holds a retained reference to the device's *primary* context
// (`cuDevicePrimaryCtxRetain`) plus the plain-integer device ordinal. The CUDA driver
// API is thread-safe and a context handle may be made current on any thread
// (`set_current` does that before `synchronize`). No `&self` method mutates Rust-side
// state, and `Drop` releases the reference exactly once (by device ordinal), so moving
// it across threads or sharing `&CudaContext` between them is sound.
unsafe impl Send for CudaContext {}
unsafe impl Sync for CudaContext {}

impl CudaContext {
    pub fn primary(device: &CudaDevice) -> Result<Self, CudaError> {
        let mut ctx: CUcontext = ptr::null_mut();
        check(
            unsafe { cuDevicePrimaryCtxRetain(&mut ctx, device.handle()) },
            "cuDevicePrimaryCtxRetain",
        )?;
        check(unsafe { cuCtxSetCurrent(ctx) }, "cuCtxSetCurrent")?;
        Ok(Self {
            device: device.handle(),
            ctx,
        })
    }

    pub fn set_current(&self) -> Result<(), CudaError> {
        check(unsafe { cuCtxSetCurrent(self.ctx) }, "cuCtxSetCurrent")
    }

    pub fn synchronize(&self) -> Result<(), CudaError> {
        self.set_current()?;
        check(unsafe { cuCtxSynchronize() }, "cuCtxSynchronize")
    }

    /// Returns `(least_priority, greatest_priority)` stream priorities for the current context.
    /// Lower numeric values represent higher scheduling priority.
    pub fn stream_priority_range(&self) -> Result<(i32, i32), CudaError> {
        self.set_current()?;
        let (mut least, mut greatest) = (0i32, 0i32);
        check(
            unsafe { cuCtxGetStreamPriorityRange(&mut least, &mut greatest) },
            "cuCtxGetStreamPriorityRange",
        )?;
        Ok((least, greatest))
    }

    pub fn raw(&self) -> CUcontext {
        self.ctx
    }
}

impl Drop for CudaContext {
    fn drop(&mut self) {
        unsafe {
            let _ = cuDevicePrimaryCtxRelease_v2(self.device);
        }
    }
}

pub struct CudaStream {
    stream: CUstream,
}

// SAFETY: a `CUstream` is an opaque driver handle that may be used from any thread
// (the driver serializes work submitted to one stream internally). `&self` methods only
// pass the handle to thread-safe driver calls; the handle is destroyed once, in `Drop`,
// which requires ownership. Ordering of the *device memory* that kernels on this stream
// touch is the caller's responsibility, exactly as on a single thread.
unsafe impl Send for CudaStream {}
unsafe impl Sync for CudaStream {}

impl CudaStream {
    pub fn new() -> Result<Self, CudaError> {
        let mut stream: CUstream = ptr::null_mut();
        check(
            unsafe { cuStreamCreate(&mut stream, CU_STREAM_DEFAULT) },
            "cuStreamCreate",
        )?;
        Ok(Self { stream })
    }

    /// Creates a non-blocking stream (`CU_STREAM_NON_BLOCKING`) so concurrent worker lanes
    /// never implicitly synchronize with legacy default-stream operations on sibling threads.
    pub fn new_non_blocking() -> Result<Self, CudaError> {
        let mut stream: CUstream = ptr::null_mut();
        check(
            unsafe { cuStreamCreate(&mut stream, CU_STREAM_NON_BLOCKING) },
            "cuStreamCreate(NON_BLOCKING)",
        )?;
        Ok(Self { stream })
    }

    /// Creates a non-blocking stream with an explicit CUDA scheduling priority from
    /// [`CudaContext::stream_priority_range`].
    pub fn new_non_blocking_with_priority(priority: i32) -> Result<Self, CudaError> {
        let mut stream: CUstream = ptr::null_mut();
        check(
            unsafe { cuStreamCreateWithPriority(&mut stream, CU_STREAM_NON_BLOCKING, priority) },
            "cuStreamCreateWithPriority",
        )?;
        Ok(Self { stream })
    }

    pub fn synchronize(&self) -> Result<(), CudaError> {
        check(
            unsafe { cuStreamSynchronize(self.stream) },
            "cuStreamSynchronize",
        )
    }

    /// Waits for copies submitted by the synchronous driver APIs on stream 0.
    pub fn synchronize_default() -> Result<(), CudaError> {
        check(
            unsafe { cuStreamSynchronize(ptr::null_mut()) },
            "cuStreamSynchronize(default)",
        )
    }

    pub fn raw(&self) -> CUstream {
        self.stream
    }
}

impl Drop for CudaStream {
    fn drop(&mut self) {
        if !self.stream.is_null() {
            unsafe {
                let _ = cuStreamDestroy_v2(self.stream);
            }
        }
    }
}

pub struct CudaEvent {
    event: CUevent,
}

// SAFETY: a `CUevent` is an opaque driver handle; `cuEventRecord`, `cuEventQuery`,
// `cuEventSynchronize` and `cuEventElapsedTime` are thread-safe driver calls and hold
// no Rust-side state. The handle is destroyed once, in `Drop`.
unsafe impl Send for CudaEvent {}
unsafe impl Sync for CudaEvent {}

impl CudaEvent {
    pub fn new() -> Result<Self, CudaError> {
        let mut event: CUevent = ptr::null_mut();
        check(
            unsafe { cuEventCreate(&mut event, CU_EVENT_DEFAULT) },
            "cuEventCreate",
        )?;
        Ok(Self { event })
    }

    /// Creates a lightweight ordering event with timing disabled (`CU_EVENT_DISABLE_TIMING`),
    /// ideal for stream fork/join dependencies and CUDA Graph capture.
    pub fn new_disable_timing() -> Result<Self, CudaError> {
        let mut event: CUevent = ptr::null_mut();
        check(
            unsafe { cuEventCreate(&mut event, CU_EVENT_DISABLE_TIMING) },
            "cuEventCreate(DISABLE_TIMING)",
        )?;
        Ok(Self { event })
    }

    pub fn record(&self, stream: &CudaStream) -> Result<(), CudaError> {
        check(
            unsafe { cuEventRecord(self.event, stream.raw()) },
            "cuEventRecord",
        )
    }

    /// Enqueues a device-side wait on `stream` until the most recent `record` of this
    /// event has completed. No host sync: the two streams stay concurrent and ordered.
    pub fn wait_on_stream(&self, stream: &CudaStream) -> Result<(), CudaError> {
        check(
            unsafe { cuStreamWaitEvent(stream.raw(), self.event, 0) },
            "cuStreamWaitEvent",
        )
    }

    pub fn synchronize(&self) -> Result<(), CudaError> {
        check(
            unsafe { cuEventSynchronize(self.event) },
            "cuEventSynchronize",
        )
    }

    /// Nonblocking completion check. `CUDA_ERROR_NOT_READY` means the event is still pending.
    pub fn is_complete(&self) -> Result<bool, CudaError> {
        let code = unsafe { cuEventQuery(self.event) };
        if code == CUDA_ERROR_NOT_READY {
            Ok(false)
        } else {
            check(code, "cuEventQuery").map(|()| true)
        }
    }

    pub fn elapsed_ms(&self, start: &CudaEvent) -> Result<f32, CudaError> {
        let mut ms: f32 = 0.0;
        check(
            unsafe { cuEventElapsedTime(&mut ms, start.event, self.event) },
            "cuEventElapsedTime",
        )?;
        Ok(ms)
    }
}

impl Drop for CudaEvent {
    fn drop(&mut self) {
        if !self.event.is_null() {
            unsafe {
                let _ = cuEventDestroy_v2(self.event);
            }
        }
    }
}

pub struct CudaGraphExec {
    exec: CUgraphExec,
}

// SAFETY: a `CUgraphExec` is an immutable instantiated graph once `capture` returns;
// `launch(&self)` only enqueues it with the thread-safe `cuGraphLaunch`. Concurrent
// launches of one executable graph are serialized by the driver. Capture uses
// `CU_STREAM_CAPTURE_MODE_THREAD_LOCAL`, so it never observes other threads' work.
// The handle is destroyed once, in `Drop`.
unsafe impl Send for CudaGraphExec {}
unsafe impl Sync for CudaGraphExec {}

impl CudaGraphExec {
    pub fn capture<F>(stream: &CudaStream, f: F) -> Result<Self, CudaError>
    where
        F: FnOnce() -> Result<(), CudaError>,
    {
        check(
            unsafe { cuStreamBeginCapture_v2(stream.raw(), CU_STREAM_CAPTURE_MODE_THREAD_LOCAL) },
            "cuStreamBeginCapture_v2",
        )?;
        if let Err(e) = f() {
            let mut abandoned: CUgraph = ptr::null_mut();
            unsafe {
                let _ = cuStreamEndCapture(stream.raw(), &mut abandoned);
                if !abandoned.is_null() {
                    let _ = cuGraphDestroy(abandoned);
                }
            }
            return Err(e);
        }
        let mut graph: CUgraph = ptr::null_mut();
        check(
            unsafe { cuStreamEndCapture(stream.raw(), &mut graph) },
            "cuStreamEndCapture",
        )?;
        let mut exec: CUgraphExec = ptr::null_mut();
        let inst_res = check(
            unsafe { cuGraphInstantiateWithFlags(&mut exec, graph, 0) },
            "cuGraphInstantiateWithFlags",
        );
        unsafe {
            let _ = cuGraphDestroy(graph);
        }
        inst_res?;
        Ok(Self { exec })
    }

    pub fn launch(&self, stream: &CudaStream) -> Result<(), CudaError> {
        check(
            unsafe { cuGraphLaunch(self.exec, stream.raw()) },
            "cuGraphLaunch",
        )
    }
}

impl Drop for CudaGraphExec {
    fn drop(&mut self) {
        if !self.exec.is_null() {
            unsafe {
                let _ = cuGraphExecDestroy(self.exec);
            }
        }
    }
}

pub struct CudaModule {
    module: CUmodule,
}

// SAFETY: a loaded `CUmodule` is immutable; `function(&self)` performs a thread-safe
// lookup (`cuModuleGetFunction`) and the returned `CudaFunction<'_>` borrows the module,
// so no function handle outlives it. The module is unloaded once, in `Drop`.
unsafe impl Send for CudaModule {}
unsafe impl Sync for CudaModule {}

impl CudaModule {
    pub fn from_cubin(cubin: &[u8]) -> Result<Self, CudaError> {
        let mut module: CUmodule = ptr::null_mut();
        check(
            unsafe { cuModuleLoadData(&mut module, cubin.as_ptr() as *const c_void) },
            "cuModuleLoadData",
        )?;
        Ok(Self { module })
    }

    pub fn function(&self, name: &str) -> Result<CudaFunction<'_>, CudaError> {
        let c_name = CString::new(name).map_err(|_| CudaError {
            code: -1,
            name: String::from("INVALID_NAME"),
            message: format!("kernel name contains interior NUL: {name}"),
            op: "cuModuleGetFunction",
        })?;
        let mut func: CUfunction = ptr::null_mut();
        check(
            unsafe { cuModuleGetFunction(&mut func, self.module, c_name.as_ptr()) },
            "cuModuleGetFunction",
        )?;
        Ok(CudaFunction {
            func,
            _module: PhantomData,
        })
    }
}

impl Drop for CudaModule {
    fn drop(&mut self) {
        if !self.module.is_null() {
            unsafe {
                let _ = cuModuleUnload(self.module);
            }
        }
    }
}

pub struct CudaFunction<'m> {
    func: CUfunction,
    _module: PhantomData<&'m CudaModule>,
}

impl<'m> CudaFunction<'m> {
    pub fn raw(&self) -> CUfunction {
        self.func
    }

    /// # Safety
    /// Caller must ensure `params` pointers match the exact kernel signature and
    /// remain valid until kernel launch completes, and device pointers are valid.
    pub unsafe fn launch(
        &self,
        grid: (u32, u32, u32),
        block: (u32, u32, u32),
        shared_mem_bytes: u32,
        stream: &CudaStream,
        params: &mut [*mut c_void],
    ) -> Result<(), CudaError> {
        check(
            cuLaunchKernel(
                self.func,
                grid.0 as c_uint,
                grid.1 as c_uint,
                grid.2 as c_uint,
                block.0 as c_uint,
                block.1 as c_uint,
                block.2 as c_uint,
                shared_mem_bytes as c_uint,
                stream.raw(),
                params.as_mut_ptr(),
                ptr::null_mut(),
            ),
            "cuLaunchKernel",
        )
    }
}

/// Raw handle of the CUDA context currently bound to this thread.
pub fn current_context_raw() -> Result<CUcontext, CudaError> {
    let mut ctx: CUcontext = ptr::null_mut();
    check(unsafe { cuCtxGetCurrent(&mut ctx) }, "cuCtxGetCurrent")?;
    Ok(ctx)
}

/// Binds a context to the calling thread (needed by the parallel weight loader).
///
/// # Safety
/// `ctx` must be a live context handle (e.g. from [`current_context_raw`] on a thread
/// whose `CudaContext` outlives every use of the handle on this thread). The driver
/// does not validate arbitrary pointers passed as contexts.
pub unsafe fn set_current_context_raw(ctx: CUcontext) -> Result<(), CudaError> {
    check(unsafe { cuCtxSetCurrent(ctx) }, "cuCtxSetCurrent")
}

/// Blocking host->device copy, used by the weight loader for device-backed arenas.
pub fn copy_to_device_sync(dst: u64, src: &[u8]) -> Result<(), CudaError> {
    if src.is_empty() {
        return Ok(());
    }
    check(
        unsafe { cuMemcpyHtoD_v2(dst, src.as_ptr() as *const c_void, src.len()) },
        "cuMemcpyHtoD_v2",
    )
}

/// Asynchronous host->device copy on `stream`.
///
/// Caller must keep `src` alive and unmodified until `stream` completes.
pub fn copy_to_device_async(
    dst: u64,
    src: &[u8],
    stream: &CudaStream,
) -> Result<(), CudaError> {
    if src.is_empty() {
        return Ok(());
    }
    check(
        unsafe {
            cuMemcpyHtoDAsync_v2(
                dst,
                src.as_ptr() as *const c_void,
                src.len(),
                stream.raw(),
            )
        },
        "cuMemcpyHtoDAsync_v2",
    )
}

/// Asynchronous device->device copy on `stream`.
pub fn copy_device_async(dst: u64, src: u64, bytes: usize, stream: &CudaStream) -> Result<(), CudaError> {
    if bytes == 0 {
        return Ok(());
    }
    check(unsafe { cuMemcpyDtoDAsync_v2(dst, src, bytes, stream.raw()) }, "cuMemcpyDtoDAsync_v2")
}

/// Blocking device->host copy, used by speculative rejection sampling for draft logits.
pub fn copy_from_device_sync(dst: &mut [u8], src: u64) -> Result<(), CudaError> {
    if dst.is_empty() {
        return Ok(());
    }
    check(
        unsafe { cuMemcpyDtoH_v2(dst.as_mut_ptr() as *mut c_void, src, dst.len()) },
        "cuMemcpyDtoH_v2",
    )
}

/// Stream-ordered device->host copy followed by `stream.synchronize()` (avoids legacy stream 0).
pub fn copy_from_device_on_stream(
    dst: &mut [u8],
    src: u64,
    stream: &CudaStream,
) -> Result<(), CudaError> {
    if dst.is_empty() {
        return Ok(());
    }
    check(
        unsafe { cuMemcpyDtoHAsync_v2(dst.as_mut_ptr() as *mut c_void, src, dst.len(), stream.raw()) },
        "cuMemcpyDtoHAsync_v2",
    )?;
    stream.synchronize()
}

pub struct DeviceBuffer {
    ptr: CUdeviceptr,
    bytes: usize,
    managed: bool,
}

// SAFETY: `DeviceBuffer` uniquely owns a device (or managed) allocation identified by
// an integer `CUdeviceptr`; it holds no host pointers. Rust-side state is immutable
// after allocation, and every operation that writes the buffer from the host
// (`copy_from_host`, `memset_zero`) takes `&mut self`. `&self` methods only read the
// pointer or enqueue reads; kernels that write through `as_device_ptr()` are ordered by
// CUDA streams/graphs, which the engine drives from one thread per stream. The
// allocation is freed once, in `Drop`.
unsafe impl Send for DeviceBuffer {}
unsafe impl Sync for DeviceBuffer {}

impl DeviceBuffer {
    pub fn alloc(bytes: usize) -> Result<Self, CudaError> {
        let alloc_bytes = bytes.max(1);
        let mut ptr: CUdeviceptr = 0;
        check(
            unsafe { cuMemAlloc_v2(&mut ptr, alloc_bytes) },
            "cuMemAlloc_v2",
        )?;
        Ok(Self {
            ptr,
            bytes,
            managed: false,
        })
    }

    pub fn alloc_managed(bytes: usize) -> Result<Self, CudaError> {
        let alloc_bytes = bytes.max(1);
        let mut ptr: CUdeviceptr = 0;
        check(
            unsafe { cuMemAllocManaged(&mut ptr, alloc_bytes, CU_MEM_ATTACH_GLOBAL) },
            "cuMemAllocManaged",
        )?;
        Ok(Self {
            ptr,
            bytes,
            managed: true,
        })
    }

    pub fn as_device_ptr(&self) -> CUdeviceptr {
        self.ptr
    }

    /// Migrates managed pages to the GPU so that streaming reads run at full
    /// local-memory bandwidth instead of C2C host bandwidth.
    pub fn prefetch_to_device(&self, stream: &CudaStream) -> Result<(), CudaError> {
        if !self.managed || self.bytes == 0 {
            return Ok(());
        }
        check(
            unsafe { cuMemPrefetchAsync(self.ptr, self.bytes, 0, stream.raw()) },
            "cuMemPrefetchAsync",
        )
    }

    pub fn len_bytes(&self) -> usize {
        self.bytes
    }

    pub fn is_managed(&self) -> bool {
        self.managed
    }

    pub fn memset_zero(&mut self, stream: &CudaStream) -> Result<(), CudaError> {
        if self.bytes == 0 {
            return Ok(());
        }
        check(
            unsafe { cuMemsetD8Async(self.ptr, 0, self.bytes, stream.raw()) },
            "cuMemsetD8Async",
        )
    }

    pub fn copy_from_host(&mut self, src: &[u8], stream: &CudaStream) -> Result<(), CudaError> {
        assert!(src.len() <= self.bytes, "copy_from_host out of bounds");
        check(
            unsafe {
                cuMemcpyHtoDAsync_v2(
                    self.ptr,
                    src.as_ptr() as *const c_void,
                    src.len(),
                    stream.raw(),
                )
            },
            "cuMemcpyHtoDAsync_v2",
        )
    }

    pub fn copy_to_host(&self, dst: &mut [u8], stream: &CudaStream) -> Result<(), CudaError> {
        assert!(dst.len() <= self.bytes, "copy_to_host out of bounds");
        check(
            unsafe {
                cuMemcpyDtoHAsync_v2(
                    dst.as_mut_ptr() as *mut c_void,
                    self.ptr,
                    dst.len(),
                    stream.raw(),
                )
            },
            "cuMemcpyDtoHAsync_v2",
        )
    }

    /// Returns a host slice view for managed memory.
    ///
    /// # Safety
    /// The buffer must be managed (asserted), every GPU write to it must have completed
    /// (synchronize the stream that wrote it), no GPU work may write it while the slice
    /// lives, and `T` must be a plain-old-data type valid for any bit pattern.
    pub unsafe fn as_host_slice<T>(&self) -> &[T] {
        assert!(self.managed, "as_host_slice requires managed buffer");
        let count = self.bytes / std::mem::size_of::<T>();
        std::slice::from_raw_parts(self.ptr as *const T, count)
    }

    /// Returns a mutable host slice view for managed memory.
    ///
    /// # Safety
    /// As for [`DeviceBuffer::as_host_slice`], and additionally no GPU work may read or
    /// write the buffer while the slice lives.
    pub unsafe fn as_host_slice_mut<T>(&mut self) -> &mut [T] {
        assert!(self.managed, "as_host_slice_mut requires managed buffer");
        let count = self.bytes / std::mem::size_of::<T>();
        std::slice::from_raw_parts_mut(self.ptr as *mut T, count)
    }
}

impl Drop for DeviceBuffer {
    fn drop(&mut self) {
        if self.ptr != 0 {
            unsafe {
                let _ = cuMemFree_v2(self.ptr);
            }
        }
    }
}

#[derive(Debug, Clone)]
pub struct SmokeResult {
    pub vec_add_ok: bool,
    pub elements_verified: usize,
    pub bandwidth_gb_s: f64,
    pub copy_bytes: usize,
    pub copy_ms: f32,
}

pub fn run_smoke_test(ctx: &CudaContext) -> Result<SmokeResult, CudaError> {
    ctx.set_current()?;
    let module = CudaModule::from_cubin(SMOKE_CUBIN)?;
    let stream = CudaStream::new()?;

    // 1. Verify vec_add_f32 on 4096 managed floats
    let n: usize = 4096;
    let bytes = n * std::mem::size_of::<f32>();
    let mut a = DeviceBuffer::alloc_managed(bytes)?;
    let mut b = DeviceBuffer::alloc_managed(bytes)?;
    let out = DeviceBuffer::alloc_managed(bytes)?;

    unsafe {
        let a_s: &mut [f32] = a.as_host_slice_mut();
        let b_s: &mut [f32] = b.as_host_slice_mut();
        for i in 0..n {
            a_s[i] = i as f32 * 0.5;
            b_s[i] = (n - i) as f32 * 0.25;
        }
    }

    let vec_add = module.function("vec_add_f32")?;
    let mut ptr_a = a.as_device_ptr();
    let mut ptr_b = b.as_device_ptr();
    let mut ptr_out = out.as_device_ptr();
    let mut n_i32 = n as i32;
    let mut params = [
        &mut ptr_a as *mut CUdeviceptr as *mut c_void,
        &mut ptr_b as *mut CUdeviceptr as *mut c_void,
        &mut ptr_out as *mut CUdeviceptr as *mut c_void,
        &mut n_i32 as *mut i32 as *mut c_void,
    ];
    let block = 256u32;
    let grid = (n as u32).div_ceil(block);
    unsafe {
        vec_add.launch((grid, 1, 1), (block, 1, 1), 0, &stream, &mut params)?;
    }
    stream.synchronize()?;

    let mut vec_add_ok = true;
    unsafe {
        let out_s: &[f32] = out.as_host_slice();
        for (i, &val) in out_s.iter().enumerate().take(n) {
            let expected = (i as f32 * 0.5) + ((n - i) as f32 * 0.25);
            if (val - expected).abs() > 1e-5 {
                vec_add_ok = false;
                break;
            }
        }
    }

    // 2. Quick 16 MiB mem_copy_u64 bandwidth sanity check
    let copy_bytes: usize = 16 * 1024 * 1024;
    let count_u64 = (copy_bytes / std::mem::size_of::<u64>()) as u64;
    let mut src = DeviceBuffer::alloc_managed(copy_bytes)?;
    let dst = DeviceBuffer::alloc_managed(copy_bytes)?;
    src.memset_zero(&stream)?;

    let mem_copy = module.function("mem_copy_u64")?;
    let mut s_ptr = src.as_device_ptr();
    let mut d_ptr = dst.as_device_ptr();
    let mut count_arg = count_u64;
    let mut copy_params = [
        &mut s_ptr as *mut CUdeviceptr as *mut c_void,
        &mut d_ptr as *mut CUdeviceptr as *mut c_void,
        &mut count_arg as *mut u64 as *mut c_void,
    ];

    // Warmup
    unsafe {
        mem_copy.launch((256, 1, 1), (256, 1, 1), 0, &stream, &mut copy_params)?;
    }
    stream.synchronize()?;

    let start = CudaEvent::new()?;
    let end = CudaEvent::new()?;
    start.record(&stream)?;
    unsafe {
        mem_copy.launch((256, 1, 1), (256, 1, 1), 0, &stream, &mut copy_params)?;
    }
    end.record(&stream)?;
    end.synchronize()?;
    let copy_ms = end.elapsed_ms(&start)?;
    let secs = (copy_ms as f64 / 1000.0).max(1e-9);
    // Read + write = 2 * copy_bytes
    let bandwidth_gb_s = (2.0 * copy_bytes as f64) / secs / 1e9;

    Ok(SmokeResult {
        vec_add_ok,
        elements_verified: n,
        bandwidth_gb_s,
        copy_bytes,
        copy_ms,
    })
}

#[cfg(test)]
pub(crate) fn test_device() -> Option<CudaDevice> {
    const CUDA_ERROR_STUB_LIBRARY: CUresult = 34;
    const CUDA_ERROR_NO_DEVICE: CUresult = 100;

    match CudaDevice::count() {
        Ok(count) if count > 0 => Some(CudaDevice::get(0).expect("failed to get CUDA device 0")),
        Ok(_) => {
            eprintln!("skipping: no CUDA device");
            None
        }
        Err(error) if matches!(error.code, CUDA_ERROR_STUB_LIBRARY | CUDA_ERROR_NO_DEVICE) => {
            eprintln!("skipping: {error}");
            None
        }
        Err(error) => panic!("{error}"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gpu_smoke_vec_add_and_bandwidth() {
        let Some(dev) = test_device() else { return };
        let info = dev.info().expect("failed to query device info");
        assert!(info.sm_count > 0);
        let ctx = CudaContext::primary(&dev).expect("failed to retain primary context");
        let res = run_smoke_test(&ctx).expect("smoke test failed");
        assert!(res.vec_add_ok, "vec_add_f32 output mismatch");
        assert_eq!(res.elements_verified, 4096);
        assert!(res.bandwidth_gb_s > 0.0);
    }
}
