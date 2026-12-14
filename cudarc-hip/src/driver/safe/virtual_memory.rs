//! Device address ranges whose VRAM is mapped and released in chunks: the address, and every
//! kernel argument or captured graph node that holds it, stays valid while the backing changes.

use std::os::raw::{c_int, c_void};

use crate::driver::result::{self, DriverError};
use crate::driver::sys;

/// A reserved device address range, of which a prefix is backed by VRAM.
#[derive(Debug)]
pub struct VirtualMemory {
    device: c_int,
    base: sys::CUdeviceptr,
    reserved: usize,
    chunk: usize,
    handles: Vec<sys::hipMemGenericAllocationHandle_t>,
}

// SAFETY: the handles are opaque driver objects, usable from any thread.
unsafe impl Send for VirtualMemory {}
unsafe impl Sync for VirtualMemory {}

fn device_prop(device: c_int) -> sys::hipMemAllocationProp {
    sys::hipMemAllocationProp {
        type_: sys::HIP_MEM_ALLOCATION_TYPE_PINNED,
        requestedHandleType: 0,
        location: sys::hipMemLocation {
            type_: sys::HIP_MEM_LOCATION_TYPE_DEVICE,
            id: device,
        },
        win32HandleMetaData: std::ptr::null_mut::<c_void>(),
        compressionType: 0,
        gpuDirectRDMACapable: 0,
        usage: 0,
    }
}

impl VirtualMemory {
    /// Reserves `bytes` of address space on `device`, in whole chunks of at least `chunk_bytes`,
    /// with no VRAM behind it yet.
    pub fn reserve(device: c_int, bytes: usize, chunk_bytes: usize) -> Result<Self, DriverError> {
        let prop = device_prop(device);
        let mut granularity = 0usize;
        unsafe {
            result::check(sys::hipMemGetAllocationGranularity(
                &mut granularity,
                &prop,
                sys::HIP_MEM_ALLOCATION_GRANULARITY_MINIMUM,
            ))?;
        }
        let chunk = chunk_bytes.max(1).next_multiple_of(granularity.max(1));
        let reserved = bytes.max(1).next_multiple_of(chunk);
        let mut base: sys::CUdeviceptr = 0;
        unsafe { result::check(sys::hipMemAddressReserve(&mut base, reserved, 0, 0, 0))? };
        Ok(Self {
            device,
            base,
            reserved,
            chunk,
            handles: Vec::new(),
        })
    }

    pub fn device_ptr(&self) -> sys::CUdeviceptr {
        self.base
    }

    pub fn reserved_bytes(&self) -> usize {
        self.reserved
    }

    pub fn mapped_bytes(&self) -> usize {
        self.handles.len() * self.chunk
    }

    /// Backs the first `bytes` of the range with VRAM, rounded up to whole chunks: maps the
    /// chunks past the current end, or unmaps and releases the ones past the new end. Freshly
    /// mapped VRAM is uninitialized.
    ///
    /// Shrinking takes effect immediately: no kernel may still be queued or running that reads
    /// past the new end.
    pub fn map_to(&mut self, bytes: usize) -> Result<(), DriverError> {
        let chunks = bytes.min(self.reserved).div_ceil(self.chunk);
        while self.handles.len() > chunks {
            self.unmap_last()?;
        }
        while self.handles.len() < chunks {
            self.map_next()?;
        }
        Ok(())
    }

    fn map_next(&mut self) -> Result<(), DriverError> {
        let prop = device_prop(self.device);
        let at = self.base + (self.handles.len() * self.chunk) as u64;
        let mut handle: sys::hipMemGenericAllocationHandle_t = std::ptr::null_mut();
        unsafe { result::check(sys::hipMemCreate(&mut handle, self.chunk, &prop, 0))? };
        let access = sys::hipMemAccessDesc {
            location: prop.location,
            flags: sys::HIP_MEM_ACCESS_FLAGS_PROT_READ_WRITE,
        };
        let mapped = unsafe {
            result::check(sys::hipMemMap(at, self.chunk, 0, handle, 0)).and_then(|()| {
                result::check(sys::hipMemSetAccess(at, self.chunk, &access, 1)).inspect_err(|_| {
                    sys::hipMemUnmap(at, self.chunk);
                })
            })
        };
        if let Err(err) = mapped {
            unsafe { sys::hipMemRelease(handle) };
            return Err(err);
        }
        self.handles.push(handle);
        Ok(())
    }

    fn unmap_last(&mut self) -> Result<(), DriverError> {
        let Some(&handle) = self.handles.last() else {
            return Ok(());
        };
        let at = self.base + ((self.handles.len() - 1) * self.chunk) as u64;
        unsafe {
            result::check(sys::hipMemUnmap(at, self.chunk))?;
            self.handles.pop();
            result::check(sys::hipMemRelease(handle))
        }
    }
}

impl Drop for VirtualMemory {
    fn drop(&mut self) {
        if let Err(err) = self.map_to(0) {
            eprintln!("cudarc-hip: virtual memory unmap failed: {err}");
        }
        unsafe { sys::hipMemAddressFree(self.base, self.reserved) };
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::driver::CudaContext;

    const MIB: usize = 1 << 20;

    #[test]
    #[ignore = "needs a HIP device"]
    fn remapped_chunks_keep_the_address_and_free_vram() {
        let ctx = CudaContext::new(0).unwrap();
        let mut memory = VirtualMemory::reserve(0, 256 * MIB, 2 * MIB).unwrap();
        assert_eq!(memory.reserved_bytes(), 256 * MIB);
        let base = memory.device_ptr();
        let (unmapped, _) = ctx.mem_get_info().unwrap();
        memory.map_to(256 * MIB - 1).unwrap();
        assert_eq!(memory.mapped_bytes(), 256 * MIB);
        let (mapped, _) = ctx.mem_get_info().unwrap();
        assert!(mapped + 200 * MIB <= unmapped, "{unmapped} -> {mapped}");

        memory.map_to(2 * MIB).unwrap();
        let (shrunk, _) = ctx.mem_get_info().unwrap();
        assert!(shrunk >= mapped + 200 * MIB, "{mapped} -> {shrunk}");

        memory.map_to(64 * MIB).unwrap();
        assert_eq!(memory.device_ptr(), base);
        let written = [7u8; 16];
        let mut read = [0u8; 16];
        let at = base + (64 * MIB - 16) as u64;
        unsafe {
            result::check(sys::hipMemcpy(
                at as *mut c_void,
                written.as_ptr().cast(),
                16,
                sys::CU_MEMCPY_HOST_TO_DEVICE,
            ))
            .unwrap();
            result::check(sys::hipMemcpy(
                read.as_mut_ptr().cast(),
                at as *const c_void,
                16,
                sys::CU_MEMCPY_DEVICE_TO_HOST,
            ))
            .unwrap();
        }
        assert_eq!(read, written);
    }
}
