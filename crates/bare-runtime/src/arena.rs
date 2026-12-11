use std::fmt;

use bare_cuda::{CudaError, DeviceBuffer};

use crate::mem_guard::{MemoryGuard, MemoryGuardError};

pub const DEFAULT_ARENA_ALIGN: usize = 256;

#[derive(Debug, Clone, Copy)]
pub struct ArenaSlice {
    pub device_ptr: u64,
    pub offset: usize,
    pub len_bytes: usize,
}

#[derive(Debug)]
pub enum ArenaError {
    Guard(MemoryGuardError),
    Cuda(CudaError),
    InvalidAlignment(usize),
    OutOfSpace {
        requested_bytes: usize,
        remaining_bytes: usize,
    },
}

impl fmt::Display for ArenaError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ArenaError::Guard(e) => write!(f, "{e}"),
            ArenaError::Cuda(e) => write!(f, "{e}"),
            ArenaError::InvalidAlignment(a) => {
                write!(f, "arena alignment must be a non-zero power of two, got {a}")
            }
            ArenaError::OutOfSpace {
                requested_bytes,
                remaining_bytes,
            } => write!(
                f,
                "unified arena out of space: requested {requested_bytes} bytes, remaining {remaining_bytes} bytes"
            ),
        }
    }
}

impl std::error::Error for ArenaError {}

impl From<MemoryGuardError> for ArenaError {
    fn from(e: MemoryGuardError) -> Self {
        ArenaError::Guard(e)
    }
}

impl From<CudaError> for ArenaError {
    fn from(e: CudaError) -> Self {
        ArenaError::Cuda(e)
    }
}

/// Bounded pre-allocated arena. Weight arenas use `cuMemAlloc` (local memory,
/// ~237 GB/s on GB10) instead of managed memory, which streams at ~163 GB/s
/// because every read has to cross the coherent C2C path.
pub struct UnifiedArena {
    buffer: DeviceBuffer,
    offset: usize,
}

impl UnifiedArena {
    pub fn allocate(capacity_bytes: usize, guard: &MemoryGuard) -> Result<Self, ArenaError> {
        guard.check_headroom(capacity_bytes as u64)?;
        let buffer = DeviceBuffer::alloc_managed(capacity_bytes)?;
        Ok(Self { buffer, offset: 0 })
    }

    pub fn allocate_device(capacity_bytes: usize, guard: &MemoryGuard) -> Result<Self, ArenaError> {
        guard.check_headroom(capacity_bytes as u64)?;
        let buffer = DeviceBuffer::alloc(capacity_bytes)?;
        Ok(Self { buffer, offset: 0 })
    }

    pub fn is_device_resident(&self) -> bool {
        !self.buffer.is_managed()
    }

    pub fn capacity_bytes(&self) -> usize {
        self.buffer.len_bytes()
    }

    pub fn used_bytes(&self) -> usize {
        self.offset
    }

    pub fn remaining_bytes(&self) -> usize {
        self.buffer.len_bytes().saturating_sub(self.offset)
    }

    pub fn reset(&mut self) {
        self.offset = 0;
    }

    pub fn alloc_aligned(&mut self, size: usize, align: usize) -> Result<ArenaSlice, ArenaError> {
        if align == 0 || !align.is_power_of_two() {
            return Err(ArenaError::InvalidAlignment(align));
        }
        let aligned_offset = (self.offset + align - 1) & !(align - 1);
        let end = aligned_offset
            .checked_add(size)
            .ok_or(ArenaError::OutOfSpace {
                requested_bytes: size,
                remaining_bytes: self.remaining_bytes(),
            })?;
        if end > self.buffer.len_bytes() {
            return Err(ArenaError::OutOfSpace {
                requested_bytes: size,
                remaining_bytes: self.remaining_bytes(),
            });
        }
        self.offset = end;
        Ok(ArenaSlice {
            device_ptr: self.buffer.as_device_ptr() + aligned_offset as u64,
            offset: aligned_offset,
            len_bytes: size,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mem_guard::MemoryGuardConfig;
    use bare_cuda::{CudaContext, CudaDevice};

    #[test]
    fn arena_alignment_reset_and_oom() {
        const CUDA_ERROR_STUB_LIBRARY: i32 = 34;
        const CUDA_ERROR_NO_DEVICE: i32 = 100;

        match CudaDevice::count() {
            Ok(count) if count > 0 => {}
            Ok(_) => {
                eprintln!("skipping: no CUDA device");
                return;
            }
            Err(error) if matches!(error.code, CUDA_ERROR_STUB_LIBRARY | CUDA_ERROR_NO_DEVICE) => {
                eprintln!("skipping: {error}");
                return;
            }
            Err(error) => panic!("{error}"),
        }
        let dev = CudaDevice::get(0).expect("CUDA device 0");
        let _ctx = CudaContext::primary(&dev).expect("primary ctx");
        let guard = MemoryGuard::new(MemoryGuardConfig {
            os_reserve_bytes: Some(crate::mem_guard::MIB),
            ..Default::default()
        });

        let mut arena = UnifiedArena::allocate(4096, &guard).expect("arena alloc");
        let s1 = arena.alloc_aligned(100, DEFAULT_ARENA_ALIGN).unwrap();
        assert_eq!(s1.offset, 0);
        assert_eq!(s1.device_ptr % DEFAULT_ARENA_ALIGN as u64, 0);

        let s2 = arena.alloc_aligned(512, DEFAULT_ARENA_ALIGN).unwrap();
        assert_eq!(s2.offset, 256);
        assert_eq!(s2.device_ptr % DEFAULT_ARENA_ALIGN as u64, 0);

        let err = arena.alloc_aligned(4000, DEFAULT_ARENA_ALIGN).unwrap_err();
        assert!(matches!(err, ArenaError::OutOfSpace { .. }));

        arena.reset();
        assert_eq!(arena.used_bytes(), 0);
        assert_eq!(arena.remaining_bytes(), 4096);
    }
}
