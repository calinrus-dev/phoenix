"""Refcounted VRAM buffer (`DeviceGPU`) with async H2D/D2H transfers and zero-copy kDLCUDA DLPack v1.0."""

from std.benchmark import keep
from .frame import DLPackHandle
from .pal import (
    PHX_DLPACK_UINT,
    PHX_PAL_OK,
    pal_gpu_buf_alloc,
    pal_gpu_buf_device_ptr,
    pal_gpu_buf_release,
    pal_gpu_buf_retain,
    pal_gpu_buf_size,
    pal_gpu_dlpack_export_plane,
    pal_gpu_last_error,
    pal_gpu_memcpy_d2h,
    pal_gpu_memcpy_h2d,
)


struct GpuBufferRef(Copyable, Movable):
    """Atomic refcounted CUDA VRAM allocation safe for zero-copy DLPack v1.0 export."""

    var handle: Int

    def __init__(out self, byte_size: Int) raises:
        var h = pal_gpu_buf_alloc(byte_size)
        if h == 0:
            raise Error("GPU VRAM allocation failed: " + pal_gpu_last_error())
        self.handle = h

    def __init__(out self, *, copy: Self):
        self.handle = copy.handle
        pal_gpu_buf_retain(self.handle)

    def __init__(out self, *, deinit move: Self):
        self.handle = move.handle

    def __deinit__(deinit self):
        pal_gpu_buf_release(self.handle)

    @always_inline
    def device_ptr(self) -> UInt64:
        return pal_gpu_buf_device_ptr(self.handle)

    @always_inline
    def byte_size(self) -> Int:
        return pal_gpu_buf_size(self.handle)

    def upload_from_addr(self, src_host_addr: Int, byte_len: Int, dst_off: Int = 0) raises:
        var rc = pal_gpu_memcpy_h2d(self.handle, dst_off, src_host_addr, byte_len)
        if rc != PHX_PAL_OK:
            raise Error("GPU H2D transfer failed: " + pal_gpu_last_error())

    def download_to_addr(self, dst_host_addr: Int, byte_len: Int, src_off: Int = 0) raises:
        var rc = pal_gpu_memcpy_d2h(dst_host_addr, self.handle, src_off, byte_len)
        if rc != PHX_PAL_OK:
            raise Error("GPU D2H transfer failed: " + pal_gpu_last_error())

    def export_dlpack_u8(
        self,
        byte_offset: Int,
        shape: List[Int64],
        strides: List[Int64],
    ) raises -> DLPackHandle:
        var s_addr = Int(shape.unsafe_ptr())
        var st_addr = Int(strides.unsafe_ptr())
        var ptr = pal_gpu_dlpack_export_plane(
            self.handle,
            byte_offset,
            PHX_DLPACK_UINT,
            8,
            Int32(len(shape)),
            s_addr,
            st_addr,
            0,
        )
        keep(shape)
        keep(strides)
        if ptr == 0:
            raise Error("GPU kDLCUDA DLPack v1.0 export failed")
        return DLPackHandle(ptr)
