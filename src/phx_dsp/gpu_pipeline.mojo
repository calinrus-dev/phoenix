"""GPU-accelerated fused video pipeline (`DeviceGPU`, CUDA Driver + NVRTC JIT, kDLCUDA DLPack v1.0)."""

from std.benchmark import keep
from phx_core import (
    DLPackHandle,
    DOMAIN_DEVICE_GPU,
    GpuBufferRef,
    PHX_PAL_OK,
    PIX_RGB24,
    PIX_RGBA,
    PIX_YUV420P,
    PlaneDesc,
    VideoFormat,
    VideoFrame,
    align_up_64,
    pal_gpu_exec_nv12_plan,
    pal_gpu_exec_video_plan,
    pal_gpu_init,
    pal_gpu_last_error,
    pal_gpu_probe,
    pal_gpu_sync,
    pal_vk_exec_video_plan_host,
    pal_vk_last_error,
    pal_vk_probe,
)
from .strip_engine import FusedVideoPlan


struct GpuDeviceInfo(Copyable, Movable):
    """Detected GPU compute device capabilities (degrades cleanly when no GPU is present)."""

    var available: Bool
    var device_id: Int
    var sm_major: Int
    var sm_minor: Int
    var sm_count: Int
    var total_vram_bytes: UInt64
    var name: String

    def __init__(out self):
        self.available = False
        self.device_id = 0
        self.sm_major = 0
        self.sm_minor = 0
        self.sm_count = 0
        self.total_vram_bytes = 0
        self.name = ""

    def vram_mib(self) -> Int:
        return Int(self.total_vram_bytes // (1024 * 1024))

    def describe(self) -> String:
        if not self.available:
            return "none (CPU-only host)"
        return (
            self.name
            + " | SM "
            + String(self.sm_major)
            + "."
            + String(self.sm_minor)
            + " ("
            + String(self.sm_count)
            + " SMs) | "
            + String(self.vram_mib())
            + " MiB VRAM | CUDA Driver + NVRTC JIT"
        )


def probe_gpu_device() -> GpuDeviceInfo:
    """Probes CUDA Driver + NVRTC availability without failing on CPU-only machines."""
    var info = GpuDeviceInfo()
    var raw = List[Int64](length=20, fill=0)  # 160 bytes = sizeof(PhxGpuInfo)
    var rc = pal_gpu_probe(Int(raw.unsafe_ptr()))
    if rc != PHX_PAL_OK:
        keep(raw)
        return info^
    var p32 = Pointer[Int32, ImmutAnyOrigin](unsafe_from_address=Int(raw.unsafe_ptr()))
    info.available = p32[unsafe_offset=0] != 0
    info.device_id = Int(p32[unsafe_offset=1])
    info.sm_major = Int(p32[unsafe_offset=2])
    info.sm_minor = Int(p32[unsafe_offset=3])
    info.sm_count = Int(p32[unsafe_offset=4])
    info.total_vram_bytes = UInt64(raw[3])
    var pb = Pointer[UInt8, ImmutAnyOrigin](
        unsafe_from_address=Int(raw.unsafe_ptr()) + 32
    )
    var name = String()
    for i in range(128):
        var c = pb[unsafe_offset=i]
        if c == 0:
            break
        name += chr(Int(c))
    info.name = name
    keep(raw)
    return info^


struct GpuVideoFrame(Copyable, Movable):
    """VRAM-resident video frame (`MemoryDomain.DeviceGPU`) with zero-copy kDLCUDA DLPack export."""

    var format: VideoFormat
    var width: Int
    var height: Int
    var storage: GpuBufferRef
    var p0: PlaneDesc
    var p1: PlaneDesc
    var p2: PlaneDesc

    def __init__(out self, format: VideoFormat, width: Int, height: Int) raises:
        var gpu_fmt = format
        gpu_fmt.domain = DOMAIN_DEVICE_GPU
        self.format = gpu_fmt
        self.width = width
        self.height = height
        self.p0 = PlaneDesc(0, 0, 0, 0)
        self.p1 = PlaneDesc(0, 0, 0, 0)
        self.p2 = PlaneDesc(0, 0, 0, 0)

        var total: Int
        if format.pixel_format == PIX_YUV420P:
            var ys = align_up_64(width)
            var cw = width // 2
            var ch = height // 2
            var cs = align_up_64(cw)
            var yb = ys * height
            var cb = cs * ch
            self.p0 = PlaneDesc(0, ys, width, height)
            self.p1 = PlaneDesc(yb, cs, cw, ch)
            self.p2 = PlaneDesc(yb + cb, cs, cw, ch)
            total = yb + 2 * cb
        elif format.pixel_format == PIX_RGB24:
            var s = align_up_64(width * 3)
            self.p0 = PlaneDesc(0, s, width, height)
            total = s * height
        elif format.pixel_format == PIX_RGBA:
            var s = align_up_64(width * 4)
            self.p0 = PlaneDesc(0, s, width, height)
            total = s * height
        else:
            raise Error("Unsupported pixel format for GpuVideoFrame")

        self.storage = GpuBufferRef(total)

    @always_inline
    def plane_dev_ptr(self, idx: Int) -> UInt64:
        var base = self.storage.device_ptr()
        if idx == 0:
            return base + UInt64(self.p0.offset)
        if idx == 1:
            return base + UInt64(self.p1.offset)
        return base + UInt64(self.p2.offset)

    def upload_from_host(self, ref host_frame: VideoFrame) raises:
        """Async H2D upload matching exact 64B-aligned plane layout."""
        if (
            host_frame.width != self.width
            or host_frame.height != self.height
            or host_frame.format.pixel_format != self.format.pixel_format
        ):
            raise Error("Host/GPU frame geometry or pixel format mismatch on upload")
        var nbytes = self.storage.byte_size()
        if host_frame.storage.byte_len() >= nbytes and host_frame.p0.stride == self.p0.stride:
            self.storage.upload_from_addr(host_frame.storage.data_addr(), nbytes, 0)
            keep(host_frame)
            return
        # Row-by-row fallback for cropped/strided views.
        if self.format.pixel_format == PIX_YUV420P:
            for r in range(self.height):
                self.storage.upload_from_addr(
                    host_frame.plane_addr(0) + r * host_frame.p0.stride,
                    self.width,
                    self.p0.offset + r * self.p0.stride,
                )
            var cw = self.width // 2
            var ch = self.height // 2
            for r in range(ch):
                self.storage.upload_from_addr(
                    host_frame.plane_addr(1) + r * host_frame.p1.stride,
                    cw,
                    self.p1.offset + r * self.p1.stride,
                )
                self.storage.upload_from_addr(
                    host_frame.plane_addr(2) + r * host_frame.p2.stride,
                    cw,
                    self.p2.offset + r * self.p2.stride,
                )
        else:
            var bpp = 4 if self.format.pixel_format == PIX_RGBA else 3
            for r in range(self.height):
                self.storage.upload_from_addr(
                    host_frame.plane_addr(0) + r * host_frame.p0.stride,
                    self.width * bpp,
                    self.p0.offset + r * self.p0.stride,
                )
        keep(host_frame)

    def download_to_host(self, mut host_frame: VideoFrame) raises:
        """Downloads VRAM frame back to host linear frame (synchronizes CUDA stream)."""
        if (
            host_frame.width != self.width
            or host_frame.height != self.height
            or host_frame.format.pixel_format != self.format.pixel_format
        ):
            raise Error("Host/GPU frame geometry or pixel format mismatch on download")
        host_frame.make_writable()
        var nbytes = self.storage.byte_size()
        if host_frame.storage.byte_len() >= nbytes and host_frame.p0.stride == self.p0.stride:
            self.storage.download_to_addr(host_frame.storage.data_addr(), nbytes, 0)
            keep(host_frame)
            return
        raise Error("Mismatched host frame stride during GPU download")

    def plane_dlpack_cuda(self, plane_idx: Int) raises -> DLPackHandle:
        """Exports one VRAM plane as a zero-copy DLPack v1.0 (`kDLCUDA`) managed tensor."""
        if self.format.pixel_format == PIX_YUV420P:
            var p = self.p0 if plane_idx == 0 else (self.p1 if plane_idx == 1 else self.p2)
            var shape = List[Int64](length=2, fill=0)
            var strides = List[Int64](length=2, fill=0)
            shape[0] = Int64(p.height)
            shape[1] = Int64(p.width)
            strides[0] = Int64(p.stride)
            strides[1] = 1
            return self.storage.export_dlpack_u8(p.offset, shape, strides)
        var ch = 4 if self.format.pixel_format == PIX_RGBA else 3
        var shape = List[Int64](length=3, fill=0)
        var strides = List[Int64](length=3, fill=0)
        shape[0] = Int64(self.height)
        shape[1] = Int64(self.width)
        shape[2] = Int64(ch)
        strides[0] = Int64(self.p0.stride)
        strides[1] = Int64(ch)
        strides[2] = 1
        return self.storage.export_dlpack_u8(self.p0.offset, shape, strides)


def _pack_gpu_video_plan(
    ref plan: FusedVideoPlan, src_w: Int, src_h: Int
) -> List[Int32]:
    """Packs FusedVideoPlan into exact 132-byte (33 Int32) C PhxGpuVideoPlan ABI layout."""
    var raw = List[Int32](length=33, fill=0)
    raw[0] = Int32(src_w)
    raw[1] = Int32(src_h)
    raw[2] = Int32(plan.dst_w)
    raw[3] = Int32(plan.dst_h)
    raw[4] = Int32(plan.crop_x)
    raw[5] = Int32(plan.crop_y)
    raw[6] = Int32(plan.crop_w)
    raw[7] = Int32(plan.crop_h)
    raw[8] = plan.src_matrix
    raw[9] = plan.src_range
    raw[10] = plan.dst_pix_fmt
    raw[11] = plan.dst_matrix
    raw[12] = plan.dst_range
    raw[13] = plan.filter_kind
    raw[14] = Int32(1 if plan.do_scale else 0)
    raw[15] = Int32(0 if plan.affine.is_identity else 1)
    var do_clamp = plan.gamma_lut.clamp_min > 0.0 or plan.gamma_lut.clamp_max < 1.0
    var do_gamma = plan.gamma_lut.gamma < 0.999999 or plan.gamma_lut.gamma > 1.000001
    raw[16] = Int32(1 if do_clamp else 0)
    raw[17] = Int32(1 if do_gamma else 0)

    var pf = Pointer[Float32, MutAnyOrigin](
        unsafe_from_address=Int(raw.unsafe_ptr()) + 72
    )
    pf[unsafe_offset=0] = plan.affine.m00
    pf[unsafe_offset=1] = plan.affine.m01
    pf[unsafe_offset=2] = plan.affine.m02
    pf[unsafe_offset=3] = plan.affine.b0
    pf[unsafe_offset=4] = plan.affine.m10
    pf[unsafe_offset=5] = plan.affine.m11
    pf[unsafe_offset=6] = plan.affine.m12
    pf[unsafe_offset=7] = plan.affine.b1
    pf[unsafe_offset=8] = plan.affine.m20
    pf[unsafe_offset=9] = plan.affine.m21
    pf[unsafe_offset=10] = plan.affine.m22
    pf[unsafe_offset=11] = plan.affine.b2
    pf[unsafe_offset=12] = plan.gamma_lut.clamp_min
    pf[unsafe_offset=13] = plan.gamma_lut.clamp_max
    pf[unsafe_offset=14] = plan.gamma_lut.gamma
    return raw^


def gpu_init_device(device_id: Int = 0) raises:
    var rc = pal_gpu_init(Int32(device_id))
    if rc != PHX_PAL_OK:
        raise Error("Failed to initialize GPU compute backend: " + pal_gpu_last_error())


def gpu_sync_stream() raises:
    var rc = pal_gpu_sync()
    if rc != PHX_PAL_OK:
        raise Error("GPU stream synchronization failed: " + pal_gpu_last_error())


def execute_gpu_fused_vram(
    ref plan: FusedVideoPlan,
    ref src: GpuVideoFrame,
    ref dst: GpuVideoFrame,
) raises:
    """Executes a fused video pipeline completely inside GPU VRAM (zero host copies)."""
    var packed = _pack_gpu_video_plan(plan, src.width, src.height)
    var rc = pal_gpu_exec_video_plan(
        Int(packed.unsafe_ptr()),
        src.plane_dev_ptr(0),
        Int32(src.p0.stride),
        src.plane_dev_ptr(1),
        Int32(src.p1.stride),
        src.plane_dev_ptr(2),
        Int32(src.p2.stride),
        dst.plane_dev_ptr(0),
        Int32(dst.p0.stride),
        dst.plane_dev_ptr(1),
        Int32(dst.p1.stride),
        dst.plane_dev_ptr(2),
        Int32(dst.p2.stride),
    )
    keep(packed)
    keep(src)
    keep(dst)
    if rc != PHX_PAL_OK:
        raise Error("GPU fused kernel launch failed: " + pal_gpu_last_error())


def execute_gpu_nv12_vram(
    ref plan: FusedVideoPlan,
    src_w: Int,
    src_h: Int,
    src_y_dev: UInt64,
    src_uv_dev: UInt64,
    src_pitch: Int,
    dst_y_dev: UInt64,
    dst_uv_dev: UInt64,
    dst_pitch: Int,
) raises:
    """Zero-copy NV12 VRAM -> NV12 VRAM fused CUDA pipeline (for NVDEC -> CUDA -> NVENC)."""
    var packed = _pack_gpu_video_plan(plan, src_w, src_h)
    var rc = pal_gpu_exec_nv12_plan(
        Int(packed.unsafe_ptr()),
        src_y_dev,
        src_uv_dev,
        Int32(src_pitch),
        dst_y_dev,
        dst_uv_dev,
        Int32(dst_pitch),
    )
    keep(packed)
    if rc != PHX_PAL_OK:
        raise Error("GPU NV12 fused kernel launch failed: " + pal_gpu_last_error())


struct GpuPipelineRunner(Movable):
    """Streaming GPU executor (CUDA/NVRTC with automatic cross-vendor Vulkan Compute fallback)."""

    var use_vulkan: Bool
    var src_gpu: Optional[GpuVideoFrame]
    var dst_gpu: Optional[GpuVideoFrame]

    def __init__(
        out self,
        src_fmt: VideoFormat,
        src_w: Int,
        src_h: Int,
        dst_fmt: VideoFormat,
        dst_w: Int,
        dst_h: Int,
        device_id: Int = 0,
        prefer_vulkan: Bool = False,
    ) raises:
        var use_vk = prefer_vulkan or (not probe_gpu_device().available)
        if use_vk and probe_vk_device().available:
            self.use_vulkan = True
            self.src_gpu = None
            self.dst_gpu = None
            return
        gpu_init_device(device_id)
        self.use_vulkan = False
        self.src_gpu = GpuVideoFrame(src_fmt, src_w, src_h)
        self.dst_gpu = GpuVideoFrame(dst_fmt, dst_w, dst_h)

    def process_frame(
        self,
        ref plan: FusedVideoPlan,
        ref src_host: VideoFrame,
        mut dst_host: VideoFrame,
    ) raises:
        """Uploads frame -> runs fused GPU kernel(s) -> downloads result into dst_host."""
        if self.use_vulkan:
            execute_vk_video_plan_host(plan, src_host, dst_host, 1)
            return
        self.src_gpu.value().upload_from_host(src_host)
        execute_gpu_fused_vram(plan, self.src_gpu.value(), self.dst_gpu.value())
        self.dst_gpu.value().download_to_host(dst_host)


struct VkDeviceInfo(Copyable, Movable):
    """Cross-vendor Vulkan 1.1+ Compute device capabilities (NVIDIA, AMD, Intel, MoltenVK)."""

    var available: Bool
    var vendor_id: UInt32
    var device_id: UInt32
    var api_major: UInt32
    var api_minor: UInt32
    var api_patch: UInt32
    var vram_bytes: UInt64
    var name: String

    def __init__(out self):
        self.available = False
        self.vendor_id = 0
        self.device_id = 0
        self.api_major = 0
        self.api_minor = 0
        self.api_patch = 0
        self.vram_bytes = 0
        self.name = ""

    def vram_mib(self) -> Int:
        return Int(self.vram_bytes // (1024 * 1024))

    def describe(self) -> String:
        if not self.available:
            return "none (Vulkan unavailable)"
        return (
            self.name
            + " | Vulkan "
            + String(self.api_major)
            + "."
            + String(self.api_minor)
            + "."
            + String(self.api_patch)
            + " | "
            + String(self.vram_mib())
            + " MiB VRAM | SPIR-V Compute"
        )


def probe_vk_device() -> VkDeviceInfo:
    """Probes Vulkan Compute runtime via dlopen without failing on headless hosts."""
    var info = VkDeviceInfo()
    var raw = List[Int64](length=36, fill=0)  # 288 bytes = sizeof(PhxVkInfo)
    var rc = pal_vk_probe(Int(raw.unsafe_ptr()))
    if rc != PHX_PAL_OK:
        keep(raw)
        return info^
    var p32 = Pointer[UInt32, ImmutAnyOrigin](unsafe_from_address=Int(raw.unsafe_ptr()))
    info.available = p32[unsafe_offset=0] != 0
    info.vendor_id = p32[unsafe_offset=1]
    info.device_id = p32[unsafe_offset=2]
    info.api_major = p32[unsafe_offset=3]
    info.api_minor = p32[unsafe_offset=4]
    info.api_patch = p32[unsafe_offset=5]
    info.vram_bytes = UInt64(raw[3])
    var pb = Pointer[UInt8, ImmutAnyOrigin](unsafe_from_address=Int(raw.unsafe_ptr()) + 32)
    var name = String()
    for i in range(256):
        var c = pb[unsafe_offset=i]
        if c == 0:
            break
        name += chr(Int(c))
    info.name = name
    keep(raw)
    return info^


def execute_vk_video_plan_host(
    ref plan: FusedVideoPlan,
    ref src: VideoFrame,
    mut dst: VideoFrame,
    vram_iters: Int = 1,
) raises:
    """Executes a fused video filter plan on any Vulkan 1.1+ Compute GPU."""
    var packed = _pack_gpu_video_plan(plan, src.width, src.height)
    var is_yuv = dst.format.pixel_format == PIX_YUV420P
    var d1 = dst.plane_addr(1) if is_yuv else 0
    var s1 = Int32(dst.p1.stride) if is_yuv else Int32(0)
    var d2 = dst.plane_addr(2) if is_yuv else 0
    var s2 = Int32(dst.p2.stride) if is_yuv else Int32(0)
    var rc = pal_vk_exec_video_plan_host(
        Int(packed.unsafe_ptr()),
        src.plane_addr(0), Int32(src.p0.stride),
        src.plane_addr(1), Int32(src.p1.stride),
        src.plane_addr(2), Int32(src.p2.stride),
        dst.plane_addr(0), Int32(dst.p0.stride),
        d1, s1, d2, s2,
        Int32(vram_iters),
    )
    keep(packed)
    keep(src)
    keep(dst)
    if rc != PHX_PAL_OK:
        raise Error("Vulkan Compute execution failed: " + pal_vk_last_error())
