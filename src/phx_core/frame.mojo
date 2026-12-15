"""Zero-copy VideoFrame, AudioFrame, crop views, and strict per-plane DLPack v1.0 export."""

from std.benchmark import keep
from .buffer import BufferRef, SideData
from .format import (
    AudioFormat,
    DOMAIN_DEVICE_GPU,
    PIX_RGB24,
    PIX_RGBA,
    PIX_RGBF32P,
    PIX_YUV420P,
    SAMPLE_F32_INTERLEAVED,
    SAMPLE_F32_PLANAR,
    SAMPLE_PCM_S16,
    VideoFormat,
    align_up_64,
)
from .pal import (
    PHX_DLPACK_FLOAT,
    PHX_DLPACK_INT,
    PHX_DLPACK_UINT,
    PHX_KDL_CPU,
    PHX_KDL_CUDA,
    pal_dlpack_export_plane,
    pal_dlpack_release,
)
from .rational import Rational64


@fieldwise_init
struct PlaneDesc(Copyable, Movable, TrivialRegisterPassable):
    """Describes one contiguous strided plane inside a VideoFrame's backing BufferRef."""

    var offset: Int
    var stride: Int
    var width: Int
    var height: Int


struct DLPackHandle(Movable):
    """RAII owner of an exported DLPack v1.0 DLManagedTensorVersioned pointer."""

    var ptr_addr: Int

    def __init__(out self, addr: Int):
        self.ptr_addr = addr

    def __init__(out self, *, deinit move: Self):
        self.ptr_addr = move.ptr_addr

    @always_inline
    def is_valid(self) -> Bool:
        return self.ptr_addr != 0

    def release(mut self):
        if self.ptr_addr != 0:
            pal_dlpack_release(self.ptr_addr)
            self.ptr_addr = 0

    def __deinit__(deinit self):
        if self.ptr_addr != 0:
            pal_dlpack_release(self.ptr_addr)


struct VideoFrame(Copyable, Movable):
    """64B-aligned refcounted video frame with CoW mutation, zero-copy crop views, and DLPack."""

    var format: VideoFormat
    var width: Int
    var height: Int
    var pts: Int64
    var timebase: Rational64
    var storage: BufferRef
    var p0: PlaneDesc
    var p1: PlaneDesc
    var p2: PlaneDesc
    var side_data: List[SideData]

    def __init__(
        out self,
        format: VideoFormat,
        width: Int,
        height: Int,
        pts: Int64 = 0,
        timebase: Rational64 = Rational64(1, 90000),
        zero_init: Bool = False,
    ) raises:
        if width <= 0 or height <= 0:
            raise Error("VideoFrame dimensions must be positive")
        if format.pixel_format == PIX_YUV420P and ((width & 1) != 0 or (height & 1) != 0):
            raise Error("YUV420p frame dimensions must be even")

        self.format = format
        self.width = width
        self.height = height
        self.pts = pts
        self.timebase = timebase
        self.p0 = PlaneDesc(0, 0, 0, 0)
        self.p1 = PlaneDesc(0, 0, 0, 0)
        self.p2 = PlaneDesc(0, 0, 0, 0)
        self.side_data = List[SideData]()

        var total_bytes: Int
        if format.pixel_format == PIX_YUV420P:
            var y_stride = align_up_64(width)
            var uv_w = width // 2
            var uv_h = height // 2
            var uv_stride = align_up_64(uv_w)
            var y_bytes = y_stride * height
            var uv_bytes = uv_stride * uv_h
            self.p0 = PlaneDesc(0, y_stride, width, height)
            self.p1 = PlaneDesc(y_bytes, uv_stride, uv_w, uv_h)
            self.p2 = PlaneDesc(y_bytes + uv_bytes, uv_stride, uv_w, uv_h)
            total_bytes = y_bytes + 2 * uv_bytes
        elif format.pixel_format == PIX_RGB24:
            var stride = align_up_64(width * 3)
            self.p0 = PlaneDesc(0, stride, width, height)
            total_bytes = stride * height
        elif format.pixel_format == PIX_RGBA:
            var stride = align_up_64(width * 4)
            self.p0 = PlaneDesc(0, stride, width, height)
            total_bytes = stride * height
        elif format.pixel_format == PIX_RGBF32P:
            var stride = align_up_64(width * 4)
            var p_bytes = stride * height
            self.p0 = PlaneDesc(0, stride, width, height)
            self.p1 = PlaneDesc(p_bytes, stride, width, height)
            self.p2 = PlaneDesc(2 * p_bytes, stride, width, height)
            total_bytes = 3 * p_bytes
        else:
            raise Error("Unsupported pixel format for VideoFrame allocation")

        self.storage = BufferRef(total_bytes, 64, zero_init)

    def __init__(out self, *, copy: Self):
        self.format = copy.format
        self.width = copy.width
        self.height = copy.height
        self.pts = copy.pts
        self.timebase = copy.timebase
        self.storage = copy.storage.copy()
        self.p0 = copy.p0
        self.p1 = copy.p1
        self.p2 = copy.p2
        self.side_data = copy.side_data.copy()

    def __init__(out self, *, deinit move: Self):
        self.format = move.format
        self.width = move.width
        self.height = move.height
        self.pts = move.pts
        self.timebase = move.timebase
        self.storage = move.storage^
        self.p0 = move.p0
        self.p1 = move.p1
        self.p2 = move.p2
        self.side_data = move.side_data^

    @always_inline
    def plane(self, idx: Int) -> PlaneDesc:
        if idx == 0:
            return self.p0
        if idx == 1:
            return self.p1
        return self.p2

    @always_inline
    def plane_addr(self, idx: Int) -> Int:
        return self.storage.data_addr() + self.plane(idx).offset

    @always_inline
    def plane_read_ptr(self, idx: Int) -> Pointer[UInt8, ImmutAnyOrigin]:
        return Pointer[UInt8, ImmutAnyOrigin](
            unsafe_from_address=self.plane_addr(idx)
        )

    @always_inline
    def plane_write_ptr(self, idx: Int) -> Pointer[UInt8, MutUntrackedOrigin]:
        return Pointer[UInt8, MutUntrackedOrigin](
            unsafe_from_address=self.plane_addr(idx)
        )

    def make_writable(mut self) raises:
        self.storage.make_unique()

    def attach_side_data(mut self, var item: SideData):
        self.side_data.append(item^)

    def crop_view(self, x: Int, y: Int, w: Int, h: Int) raises -> VideoFrame:
        """Returns a zero-copy cropped view sharing backing storage. Enforces even coords on YUV420p."""
        if x < 0 or y < 0 or w <= 0 or h <= 0 or x + w > self.width or y + h > self.height:
            raise Error("Crop region out of frame bounds")
        if self.format.pixel_format == PIX_YUV420P:
            if (x & 1) != 0 or (y & 1) != 0 or (w & 1) != 0 or (h & 1) != 0:
                raise Error(
                    "Zero-copy YUV420p crop requires even x, y, w, h to preserve chroma phase"
                )

        var view = self.copy()
        view.width = w
        view.height = h
        if self.format.pixel_format == PIX_YUV420P:
            view.p0 = PlaneDesc(
                self.p0.offset + y * self.p0.stride + x,
                self.p0.stride,
                w,
                h,
            )
            var cx = x // 2
            var cy = y // 2
            var cw = w // 2
            var ch = h // 2
            view.p1 = PlaneDesc(
                self.p1.offset + cy * self.p1.stride + cx,
                self.p1.stride,
                cw,
                ch,
            )
            view.p2 = PlaneDesc(
                self.p2.offset + cy * self.p2.stride + cx,
                self.p2.stride,
                cw,
                ch,
            )
        elif self.format.pixel_format == PIX_RGB24:
            view.p0 = PlaneDesc(
                self.p0.offset + y * self.p0.stride + x * 3,
                self.p0.stride,
                w,
                h,
            )
        elif self.format.pixel_format == PIX_RGBA:
            view.p0 = PlaneDesc(
                self.p0.offset + y * self.p0.stride + x * 4,
                self.p0.stride,
                w,
                h,
            )
        elif self.format.pixel_format == PIX_RGBF32P:
            view.p0 = PlaneDesc(
                self.p0.offset + y * self.p0.stride + x * 4,
                self.p0.stride,
                w,
                h,
            )
            view.p1 = PlaneDesc(
                self.p1.offset + y * self.p1.stride + x * 4,
                self.p1.stride,
                w,
                h,
            )
            view.p2 = PlaneDesc(
                self.p2.offset + y * self.p2.stride + x * 4,
                self.p2.stride,
                w,
                h,
            )
        return view^

    def export_plane_dlpack(self, plane_idx: Int) raises -> DLPackHandle:
        """Exports a single plane as a strict DLPack v1.0 DLManagedTensorVersioned."""
        var n_planes = self.format.plane_count()
        if plane_idx < 0 or plane_idx >= n_planes:
            raise Error("DLPack plane index out of range")

        var pd = self.plane(plane_idx)
        var dev_type = PHX_KDL_CUDA if self.format.domain == DOMAIN_DEVICE_GPU else PHX_KDL_CPU

        var shape = List[Int64](length=3, fill=0)
        var strides = List[Int64](length=3, fill=0)
        var ndim: Int32 = 2
        var dtype_code: UInt8 = PHX_DLPACK_UINT
        var dtype_bits: UInt8 = 8

        if self.format.pixel_format == PIX_YUV420P:
            shape[0] = Int64(pd.height)
            shape[1] = Int64(pd.width)
            strides[0] = Int64(pd.stride)
            strides[1] = 1
            ndim = 2
        elif self.format.pixel_format == PIX_RGB24:
            shape[0] = Int64(pd.height)
            shape[1] = Int64(pd.width)
            shape[2] = 3
            strides[0] = Int64(pd.stride)
            strides[1] = 3
            strides[2] = 1
            ndim = 3
        elif self.format.pixel_format == PIX_RGBA:
            shape[0] = Int64(pd.height)
            shape[1] = Int64(pd.width)
            shape[2] = 4
            strides[0] = Int64(pd.stride)
            strides[1] = 4
            strides[2] = 1
            ndim = 3
        elif self.format.pixel_format == PIX_RGBF32P:
            dtype_code = PHX_DLPACK_FLOAT
            dtype_bits = 32
            shape[0] = Int64(pd.height)
            shape[1] = Int64(pd.width)
            strides[0] = Int64(pd.stride // 4)
            strides[1] = 1
            ndim = 2

        var addr = pal_dlpack_export_plane(
            self.storage.handle,
            pd.offset,
            dev_type,
            0,
            dtype_code,
            dtype_bits,
            ndim,
            Int(shape.unsafe_ptr()),
            Int(strides.unsafe_ptr()),
            0,
        )
        keep(shape)
        keep(strides)
        if addr == 0:
            raise Error("DLPack plane export failed")
        return DLPackHandle(addr)


struct AudioFrame(Copyable, Movable):
    """64B-aligned refcounted audio buffer supporting PCM16, interleaved F32, and planar F32."""

    var format: AudioFormat
    var num_samples: Int
    var channel_stride: Int
    var pts: Int64
    var timebase: Rational64
    var storage: BufferRef
    var side_data: List[SideData]

    def __init__(
        out self,
        format: AudioFormat,
        num_samples: Int,
        pts: Int64 = 0,
        timebase: Rational64 = Rational64(1, 48000),
        zero_init: Bool = False,
    ) raises:
        if format.channels <= 0 or format.sample_rate <= 0 or num_samples < 0:
            raise Error("Invalid AudioFrame parameters")
        self.format = format
        self.num_samples = num_samples
        self.pts = pts
        self.timebase = timebase
        self.side_data = List[SideData]()

        var total_bytes: Int
        if format.sample_format == SAMPLE_F32_PLANAR:
            self.channel_stride = align_up_64(num_samples * 4)
            total_bytes = self.channel_stride * format.channels
        else:
            self.channel_stride = 0
            total_bytes = num_samples * format.channels * format.bytes_per_sample()

        self.storage = BufferRef(total_bytes, 64, zero_init)

    def __init__(out self, *, copy: Self):
        self.format = copy.format
        self.num_samples = copy.num_samples
        self.channel_stride = copy.channel_stride
        self.pts = copy.pts
        self.timebase = copy.timebase
        self.storage = copy.storage.copy()
        self.side_data = copy.side_data.copy()

    def __init__(out self, *, deinit move: Self):
        self.format = move.format
        self.num_samples = move.num_samples
        self.channel_stride = move.channel_stride
        self.pts = move.pts
        self.timebase = move.timebase
        self.storage = move.storage^
        self.side_data = move.side_data^

    @always_inline
    def f32_ptr(self) -> Pointer[Float32, MutUntrackedOrigin]:
        return Pointer[Float32, MutUntrackedOrigin](
            unsafe_from_address=self.storage.data_addr()
        )

    @always_inline
    def channel_f32_ptr(self, ch: Int) -> Pointer[Float32, MutUntrackedOrigin]:
        return Pointer[Float32, MutUntrackedOrigin](
            unsafe_from_address=self.storage.data_addr() + ch * self.channel_stride
        )

    def make_writable(mut self) raises:
        self.storage.make_unique()

    def export_dlpack(self) raises -> DLPackHandle:
        var dev_type = PHX_KDL_CUDA if self.format.domain == DOMAIN_DEVICE_GPU else PHX_KDL_CPU
        var shape = List[Int64](length=2, fill=0)
        var strides = List[Int64](length=2, fill=0)
        var dtype_code: UInt8 = PHX_DLPACK_FLOAT
        var dtype_bits: UInt8 = 32

        if self.format.sample_format == SAMPLE_PCM_S16:
            dtype_code = PHX_DLPACK_INT
            dtype_bits = 16
            shape[0] = Int64(self.num_samples)
            shape[1] = Int64(self.format.channels)
            strides[0] = Int64(self.format.channels)
            strides[1] = 1
        elif self.format.sample_format == SAMPLE_F32_INTERLEAVED:
            shape[0] = Int64(self.num_samples)
            shape[1] = Int64(self.format.channels)
            strides[0] = Int64(self.format.channels)
            strides[1] = 1
        elif self.format.sample_format == SAMPLE_F32_PLANAR:
            shape[0] = Int64(self.format.channels)
            shape[1] = Int64(self.num_samples)
            strides[0] = Int64(self.channel_stride // 4)
            strides[1] = 1

        var addr = pal_dlpack_export_plane(
            self.storage.handle,
            0,
            dev_type,
            0,
            dtype_code,
            dtype_bits,
            2,
            Int(shape.unsafe_ptr()),
            Int(strides.unsafe_ptr()),
            0,
        )
        keep(shape)
        keep(strides)
        if addr == 0:
            raise Error("DLPack audio export failed")
        return DLPackHandle(addr)
