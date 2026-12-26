//! What `gpu/src` uses of cuda-oxide's `cuda-core`, on the CPU: device
//! memory is the host's, and a stream has done its work when the call that
//! gave it returns.

use std::alloc::{Layout, alloc_zeroed, dealloc, handle_alloc_error};
use std::fmt;
use std::marker::PhantomData;
use std::ops::Range;
use std::ptr::NonNull;
use std::sync::Arc;

/// An address in device memory: here one of the host's.
pub type CUdeviceptr = u64;

/// Values whose bytes may be copied to and from a device, all zeroes among
/// them.
///
/// # Safety
/// As cuda-oxide's: no pointers to the host, no padding that is read.
pub unsafe trait DeviceCopy: Copy {}

macro_rules! device_copy {
    ($($t:ty),*) => { $(unsafe impl DeviceCopy for $t {})* };
}
device_copy!(f64, f32, u8, u32, i32, u64, usize);
unsafe impl<T: DeviceCopy, const N: usize> DeviceCopy for [T; N] {}

/// A call that the driver refuses.
#[derive(Clone, Copy, PartialEq, Eq)]
pub struct DriverError(&'static str);

impl fmt::Display for DriverError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.0)
    }
}

impl fmt::Debug for DriverError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Display::fmt(self, f)
    }
}

impl std::error::Error for DriverError {}

/// The host as the one CUDA device.
pub struct CudaContext(());

impl CudaContext {
    /// Device `ordinal`: there is a device 0 only.
    pub fn new(ordinal: usize) -> Result<Arc<Self>, DriverError> {
        match ordinal {
            0 => Ok(Arc::new(Self(()))),
            _ => Err(DriverError("the stand-in has one device")),
        }
    }

    pub fn device_name(&self) -> Result<String, DriverError> {
        Ok("the CPU, in place of a card".into())
    }

    pub fn compute_capability(&self) -> Result<(i32, i32), DriverError> {
        Ok((0, 0))
    }

    /// Bounds a launch's blocks as a laptop's card would (`Gpu::spread`).
    pub fn multiprocessor_count(&self) -> Result<u32, DriverError> {
        Ok(16)
    }

    pub fn default_stream(self: &Arc<Self>) -> Arc<Stream> {
        Arc::new(Stream(()))
    }

    pub fn bind_to_thread(&self) -> Result<(), DriverError> {
        Ok(())
    }
}

/// A stream whose work is done as it is given.
pub struct Stream(());

impl Stream {
    pub fn synchronize(&self) -> Result<(), DriverError> {
        Ok(())
    }

    pub fn cu_stream(&self) -> &Self {
        self
    }
}

/// The shape of a launch.
#[derive(Clone, Copy, Debug)]
pub struct LaunchConfig {
    pub grid_dim: (u32, u32, u32),
    pub block_dim: (u32, u32, u32),
    pub shared_mem_bytes: u32,
}

impl LaunchConfig {
    /// At least `n` threads in blocks of 256.
    pub fn for_num_elems(n: u32) -> Self {
        Self {
            grid_dim: (n.div_ceil(256), 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        }
    }
}

/// An array on the device: here one on the heap, which kernels write
/// through its address as well.
pub struct DeviceBuffer<T> {
    ptr: NonNull<T>,
    len: usize,
    context: CudaContext,
}

// SAFETY: it owns its values, as a `Box<[T]>`
unsafe impl<T: Send> Send for DeviceBuffer<T> {}
unsafe impl<T: Sync> Sync for DeviceBuffer<T> {}

impl<T> DeviceBuffer<T> {
    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn num_bytes(&self) -> usize {
        self.len * size_of::<T>()
    }

    pub fn cu_deviceptr(&self) -> CUdeviceptr {
        self.ptr.as_ptr().expose_provenance() as CUdeviceptr
    }

    /// The elements `range`.
    pub fn slice(&self, range: Range<usize>) -> Result<DeviceBufferView<'_, T>, DriverError> {
        if range.start > range.end || range.end > self.len {
            return Err(DriverError("CUDA_ERROR_INVALID_VALUE"));
        }
        Ok(DeviceBufferView {
            // SAFETY: within the allocation
            ptr: unsafe { self.ptr.add(range.start) },
            len: range.len(),
            context: &self.context,
            buffer: PhantomData,
        })
    }

    /// The values, as a kernel's `&[T]` reads them.
    pub fn as_slice(&self) -> &[T] {
        // SAFETY: `len` values, initialized since the buffer was made
        unsafe { std::slice::from_raw_parts(self.ptr.as_ptr(), self.len) }
    }

    /// The values, as a kernel's `DisjointSlice<T>` writes them.
    pub fn as_mut_slice(&mut self) -> &mut [T] {
        // SAFETY: as in `as_slice`, the buffer borrowed alone
        unsafe { std::slice::from_raw_parts_mut(self.ptr.as_ptr(), self.len) }
    }
}

impl<T: DeviceCopy> DeviceBuffer<T> {
    pub fn zeroed(_: &Stream, len: usize) -> Result<Self, DriverError> {
        let layout = Layout::array::<T>(len).map_err(|_| DriverError("an array too large"))?;
        let ptr = if layout.size() == 0 {
            NonNull::dangling()
        } else {
            // SAFETY: a layout of some bytes; zeroes are a value of a
            // `DeviceCopy` type
            NonNull::new(unsafe { alloc_zeroed(layout) }.cast())
                .unwrap_or_else(|| handle_alloc_error(layout))
        };
        Ok(Self {
            ptr,
            len,
            context: CudaContext(()),
        })
    }

    pub fn from_host(stream: &Stream, values: &[T]) -> Result<Self, DriverError> {
        let mut buffer = Self::zeroed(stream, values.len())?;
        buffer.as_mut_slice().copy_from_slice(values);
        Ok(buffer)
    }

    pub fn to_host_vec(&self, _: &Stream) -> Result<Vec<T>, DriverError> {
        Ok(self.as_slice().to_vec())
    }

    /// The values into the first of `to`.
    pub fn copy_to_host(&self, _: &Stream, to: &mut [T]) -> Result<(), DriverError> {
        to[..self.len].copy_from_slice(self.as_slice());
        Ok(())
    }

    /// `from`, as many values as the buffer's.
    pub fn copy_from_host(&mut self, _: &Stream, from: &[T]) -> Result<(), DriverError> {
        self.as_mut_slice().copy_from_slice(from);
        Ok(())
    }

    /// `from`, as many values as the buffer's.
    pub fn copy_from_device_async(&mut self, from: &Self, _: &Stream) -> Result<(), DriverError> {
        self.as_mut_slice().copy_from_slice(from.as_slice());
        Ok(())
    }

    /// `from`, as many values as the buffer's.
    ///
    /// # Safety
    /// None is asked here: a card reads `from` later.
    pub unsafe fn copy_from_host_async_unchecked(
        &mut self,
        stream: &Stream,
        from: &[T],
    ) -> Result<(), DriverError> {
        self.copy_from_host(stream, from)
    }

    pub fn zero_async(&mut self, _: &Stream) -> Result<(), DriverError> {
        // SAFETY: zeroes are a value of a `DeviceCopy` type
        self.as_mut_slice().fill(unsafe { std::mem::zeroed() });
        Ok(())
    }
}

impl<T> Drop for DeviceBuffer<T> {
    fn drop(&mut self) {
        let layout = Layout::array::<T>(self.len).expect("the layout it was made with");
        if layout.size() > 0 {
            // SAFETY: allocated by `zeroed` with this layout
            unsafe { dealloc(self.ptr.as_ptr().cast(), layout) }
        }
    }
}

/// A part of a [`DeviceBuffer`].
pub struct DeviceBufferView<'a, T> {
    ptr: NonNull<T>,
    len: usize,
    context: &'a CudaContext,
    buffer: PhantomData<&'a DeviceBuffer<T>>,
}

impl<T> DeviceBufferView<'_, T> {
    pub fn num_bytes(&self) -> usize {
        self.len * size_of::<T>()
    }

    pub fn cu_deviceptr(&self) -> CUdeviceptr {
        self.ptr.as_ptr().expose_provenance() as CUdeviceptr
    }

    pub fn context(&self) -> &CudaContext {
        self.context
    }

    pub fn storage(&self) -> RawDeviceBuffer {
        RawDeviceBuffer(())
    }
}

/// The allocation under a buffer, whose uses in flight cuda-oxide counts.
pub struct RawDeviceBuffer(());

/// A use of an allocation.
pub struct Lease(());

impl RawDeviceBuffer {
    pub fn acquire(&self, _: &Stream, _: bool, _: bool) -> Result<Lease, DriverError> {
        Ok(Lease(()))
    }
}

pub mod memory {
    use super::{CUdeviceptr, DriverError, Stream};

    /// Copies `num_bytes` from the device's `from` to the host's `to`.
    ///
    /// # Safety
    /// Both hold `num_bytes`.
    pub unsafe fn memcpy_dtoh_async<T>(
        to: *mut T,
        from: CUdeviceptr,
        num_bytes: usize,
        _: &Stream,
    ) -> Result<(), DriverError> {
        let from = std::ptr::with_exposed_provenance::<u8>(from as usize);
        // SAFETY: the caller's promise
        unsafe { std::ptr::copy_nonoverlapping(from, to.cast::<u8>(), num_bytes) };
        Ok(())
    }
}
