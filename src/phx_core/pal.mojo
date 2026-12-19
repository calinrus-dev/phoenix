"""Single C11 FFI boundary (`phx_core.pal`) for Phoenix OS/Threads/GPU/Codecs/NVCodec."""
from std.memory import OpaquePointer

from std.benchmark import keep
from std.ffi import external_call

comptime PHX_PAL_OK: Int32 = 0
comptime PHX_KDL_CPU: Int32 = 1
comptime PHX_KDL_CUDA: Int32 = 2
comptime PHX_DLPACK_INT: UInt8 = 0
comptime PHX_DLPACK_UINT: UInt8 = 1
comptime PHX_DLPACK_FLOAT: UInt8 = 2

comptime PHX_CODEC_OK: Int32 = 0
comptime PHX_CODEC_AGAIN: Int32 = 1
comptime PHX_CODEC_EOF: Int32 = 2
comptime PHX_CODEC_ERR: Int32 = -1
comptime PHX_CODEC_UNAVAIL: Int32 = -2

comptime PHX_CAP_DAV1D: UInt32 = 1
comptime PHX_CAP_SVTAV1: UInt32 = 2
comptime PHX_CAP_OPENH264: UInt32 = 4
comptime PHX_CAP_OPUS: UInt32 = 8
comptime PHX_CAP_FLAC: UInt32 = 16

comptime PHX_HWCAP_NVDEC: UInt32 = 1
comptime PHX_HWCAP_NVENC: UInt32 = 2
comptime PHX_HW_CODEC_H264: Int32 = 1
comptime PHX_HW_CODEC_HEVC: Int32 = 2
comptime PHX_HW_CODEC_AV1: Int32 = 3

comptime StripJobFn = def(
    UInt32, UInt32, UInt32, OpaquePointer[MutUntrackedOrigin]
) thin abi("C") -> None

comptime StageThreadFn = def(OpaquePointer[MutUntrackedOrigin]) thin abi("C") -> None


@always_inline
def _optr(addr: Int) -> Optional[OpaquePointer[MutUntrackedOrigin]]:
    if addr == 0:
        return None
    return OpaquePointer[MutUntrackedOrigin](unsafe_from_address=addr)


@always_inline
def _u8_in(addr: Int) -> Optional[Pointer[UInt8, ImmAnyOrigin]]:
    if addr == 0:
        return None
    return Pointer[UInt8, ImmAnyOrigin](unsafe_from_address=addr)


@always_inline
def _u8_out(addr: Int) -> Optional[Pointer[UInt8, MutAnyOrigin]]:
    if addr == 0:
        return None
    return Pointer[UInt8, MutAnyOrigin](unsafe_from_address=addr)


def _cstr_to_string(addr: Int, max_len: Int = 512) -> String:
    if addr == 0:
        return ""
    var ptr = Pointer[UInt8, ImmAnyOrigin](unsafe_from_address=addr)
    var out = String()
    for i in range(max_len):
        var b = ptr[unsafe_offset=i]
        if b == 0:
            break
        out += chr(Int(b))
    return out


def _alloc_cstr(text: String) -> Int:
    var bytes = text.as_bytes()
    var n = len(bytes)
    var buf_addr = pal_alloc_aligned(n + 1, 64)
    if buf_addr == 0:
        return 0
    var p = Pointer[UInt8, MutUntrackedOrigin](unsafe_from_address=buf_addr)
    for i in range(n):
        p[unsafe_offset=i] = bytes[i]
    p[unsafe_offset=n] = 0
    keep(bytes)
    return buf_addr


# ==================== Allocator, Timing, Threads & Async Queues ====================


@always_inline
def pal_alloc_aligned(byte_size: Int, alignment: Int = 64) -> Int:
    return external_call["stolas_alloc_aligned", Int](UInt64(byte_size), UInt64(alignment))


@always_inline
def pal_alloc_zeroed(byte_size: Int, alignment: Int = 64) -> Int:
    return external_call["stolas_alloc_zeroed", Int](UInt64(byte_size), UInt64(alignment))


@always_inline
def pal_free_aligned(addr: Int):
    if addr != 0:
        external_call["stolas_free_aligned", NoneType](_optr(addr))


@always_inline
def pal_time_ns() -> UInt64:
    return external_call["stolas_time_ns", UInt64]()


@always_inline
def pal_cpu_count() -> Int:
    return Int(external_call["stolas_cpu_count", UInt32]())


@always_inline
def pal_peak_rss_kb() -> UInt64:
    return external_call["stolas_peak_rss_kb", UInt64]()


def pal_write_stderr(msg: String):
    var bytes = msg.as_bytes()
    if len(bytes) > 0:
        external_call["stolas_write_stderr", NoneType](
            _u8_in(Int(bytes.unsafe_ptr())), UInt64(len(bytes))
        )
        keep(bytes)


def pal_exit(code: Int32):
    external_call["stolas_exit", NoneType](code)


@always_inline
def pal_pool_init(max_threads: Int = 0) -> Int32:
    return external_call["stolas_job_pool_init_with_threads", Int32](UInt32(max_threads))


@always_inline
def pal_pool_dispatch(
    fn_ptr: StripJobFn,
    ctx_addr: Int,
    item_count: Int,
    grain_size: Int,
    requested_threads: Int = 0,
):
    external_call["stolas_work_pool_dispatch", NoneType](
        fn_ptr, _optr(ctx_addr), UInt32(item_count), UInt32(grain_size), UInt32(requested_threads)
    )


@always_inline
def pal_pool_shutdown():
    external_call["stolas_job_pool_shutdown", NoneType]()


@always_inline
def pal_pool_thread_count() -> Int:
    return Int(external_call["stolas_job_pool_thread_count", UInt32]())


def pal_thread_spawn(fn_ptr: StageThreadFn, ctx_addr: Int) -> Int:
    return external_call["stolas_thread_spawn", Int](fn_ptr, _optr(ctx_addr))


def pal_thread_join(thread_handle: Int):
    if thread_handle != 0:
        external_call["stolas_thread_join", NoneType](_optr(thread_handle))


def pal_queue_create(capacity: Int) -> Int:
    return external_call["stolas_queue_create", Int](UInt32(capacity))


def pal_queue_push(q: Int, item_addr: Int) -> Int32:
    return external_call["stolas_queue_push", Int32](_optr(q), _optr(item_addr))


def pal_queue_pop(q: Int, out_item_ptr_addr: Int) -> Int32:
    return external_call["stolas_queue_pop", Int32](_optr(q), _optr(out_item_ptr_addr))


def pal_queue_close(q: Int):
    if q != 0:
        external_call["stolas_queue_close", NoneType](_optr(q))


def pal_queue_destroy(q: Int):
    if q != 0:
        external_call["stolas_queue_destroy", NoneType](_optr(q))


# ==================== Refcounted CoW Buffers & File I/O ====================


@always_inline
def pal_buf_alloc(byte_size: Int, alignment: Int = 64, zero_init: Bool = False) -> Int:
    return external_call["stolas_buf_alloc", Int](
        UInt64(byte_size), UInt64(alignment), UInt32(1 if zero_init else 0)
    )


@always_inline
def pal_buf_retain(handle: Int):
    if handle != 0:
        external_call["stolas_buf_retain", NoneType](_optr(handle))


@always_inline
def pal_buf_release(handle: Int):
    if handle != 0:
        external_call["stolas_buf_release", NoneType](_optr(handle))


@always_inline
def pal_buf_refcount(handle: Int) -> Int64:
    return 0 if handle == 0 else external_call["stolas_buf_refcount", Int64](_optr(handle))


@always_inline
def pal_buf_data(handle: Int) -> Int:
    return 0 if handle == 0 else external_call["stolas_buf_data", Int](_optr(handle))


@always_inline
def pal_buf_size(handle: Int) -> Int:
    return 0 if handle == 0 else Int(external_call["stolas_buf_size", UInt64](_optr(handle)))


struct MappedFile(Movable):
    """RAII zero-copy mmap file reader with automatic pipe/empty-file fallback."""

    var data_addr: Int
    var size: Int
    var is_mmap: UInt32

    def __init__(out self, path: String) raises:
        self.data_addr = 0
        self.size = 0
        self.is_mmap = 0
        var cpath = _alloc_cstr(path)
        if cpath == 0:
            raise Error("Failed to allocate path buffer")
        var out_data: Int = 0
        var out_size: UInt64 = 0
        var out_mmap: UInt32 = 0
        var rc = external_call["stolas_file_read_open", Int32](
            _u8_in(cpath), Pointer(to=out_data), Pointer(to=out_size), Pointer(to=out_mmap)
        )
        pal_free_aligned(cpath)
        if rc != PHX_PAL_OK:
            raise Error("Failed to open input file: " + path)
        self.data_addr = out_data
        self.size = Int(out_size)
        self.is_mmap = out_mmap

    def __init__(out self, *, deinit move: Self):
        self.data_addr = move.data_addr
        self.size = move.size
        self.is_mmap = move.is_mmap

    def __deinit__(deinit self):
        if self.data_addr != 0:
            external_call["stolas_file_read_close", NoneType](
                Pointer[UInt8, MutUntrackedOrigin](unsafe_from_address=self.data_addr),
                UInt64(self.size),
                self.is_mmap,
            )

    @always_inline
    def ptr(self) -> Pointer[UInt8, ImmAnyOrigin]:
        # Empty 0-byte files have data_addr == 0; return aligned dangling address (never dereferenced when size == 0).
        return Pointer[UInt8, ImmAnyOrigin](unsafe_from_address=self.data_addr if self.data_addr != 0 else 64)


def pal_file_write_all(path: String, data_addr: Int, size: Int) raises:
    var cpath = _alloc_cstr(path)
    if cpath == 0:
        raise Error("Failed to allocate path buffer")
    var rc = external_call["stolas_file_write_all", Int32](
        _u8_in(cpath), _u8_in(data_addr), UInt64(size)
    )
    pal_free_aligned(cpath)
    if rc != PHX_PAL_OK:
        raise Error("Failed to write output file: " + path)


struct BufferedWriter(Movable):
    """RAII 4 MiB buffered file writer for constant-RAM multi-frame streaming."""

    var handle: Int

    def __init__(out self, path: String) raises:
        var cpath = _alloc_cstr(path)
        if cpath == 0:
            raise Error("Failed to allocate path buffer")
        var h = external_call["stolas_writer_open", Int](_u8_in(cpath))
        pal_free_aligned(cpath)
        if h == 0:
            raise Error("Failed to open output file for writing: " + path)
        self.handle = h

    def __init__(out self, *, deinit move: Self):
        self.handle = move.handle

    def write_raw(self, data_addr: Int, byte_len: Int) raises:
        if byte_len <= 0:
            return
        var rc = external_call["stolas_writer_write", Int32](
            _optr(self.handle), _u8_in(data_addr), UInt64(byte_len)
        )
        if rc != PHX_PAL_OK:
            raise Error("Buffered write failed")

    def write_string(self, text: String) raises:
        var bytes = text.as_bytes()
        if len(bytes) == 0:
            return
        self.write_raw(Int(bytes.unsafe_ptr()), len(bytes))
        keep(bytes)

    def flush(self) raises:
        if self.handle != 0:
            if external_call["stolas_writer_flush", Int32](_optr(self.handle)) != PHX_PAL_OK:
                raise Error("Buffered flush failed")

    def close(mut self) raises:
        if self.handle != 0:
            var h = self.handle
            self.handle = 0
            if external_call["stolas_writer_close", Int32](_optr(h)) != PHX_PAL_OK:
                raise Error("Buffered close failed")

    def __deinit__(deinit self):
        if self.handle != 0:
            _ = external_call["stolas_writer_close", Int32](_optr(self.handle))


def pal_dlpack_export_plane(
    buf_handle: Int, byte_offset: Int, device_type: Int32, device_id: Int32,
    dtype_code: UInt8, dtype_bits: UInt8, ndim: Int32, shape_addr: Int,
    strides_addr: Int, flags: UInt64 = 0,
) -> Int:
    return external_call["stolas_dlpack_export_buffer", Int](
        _optr(buf_handle), UInt64(byte_offset), device_type, device_id,
        dtype_code, dtype_bits, ndim,
        Pointer[Int64, ImmAnyOrigin](unsafe_from_address=shape_addr),
        Pointer[Int64, ImmAnyOrigin](unsafe_from_address=strides_addr),
        flags,
    )


def pal_dlpack_release(dlpack_addr: Int):
    if dlpack_addr != 0:
        external_call["stolas_dlpack_consume_and_release", NoneType](_optr(dlpack_addr))


# ==================== GPU Compute Backend (CUDA Driver + NVRTC) ====================


def pal_gpu_probe(info_buf_addr: Int) -> Int32:
    return external_call["phx_gpu_probe", Int32](_optr(info_buf_addr))


def pal_gpu_init(device_id: Int32 = 0) -> Int32:
    return external_call["phx_gpu_init", Int32](device_id)


def pal_gpu_shutdown():
    external_call["phx_gpu_shutdown", NoneType]()


def pal_gpu_sync() -> Int32:
    return external_call["phx_gpu_sync", Int32]()


def pal_gpu_last_error() -> String:
    return _cstr_to_string(external_call["phx_gpu_last_error", Int]())


def pal_gpu_buf_alloc(byte_size: Int) -> Int:
    return external_call["phx_gpu_buf_alloc", Int](UInt64(byte_size))


def pal_gpu_buf_retain(handle: Int):
    if handle != 0:
        external_call["phx_gpu_buf_retain", NoneType](_optr(handle))


def pal_gpu_buf_release(handle: Int):
    if handle != 0:
        external_call["phx_gpu_buf_release", NoneType](_optr(handle))


def pal_gpu_buf_device_ptr(handle: Int) -> UInt64:
    return 0 if handle == 0 else external_call["phx_gpu_buf_device_ptr", UInt64](_optr(handle))


def pal_gpu_buf_size(handle: Int) -> Int:
    return 0 if handle == 0 else Int(external_call["phx_gpu_buf_size", UInt64](_optr(handle)))


def pal_gpu_memcpy_h2d(dst_handle: Int, dst_off: Int, src_host_addr: Int, byte_len: Int) -> Int32:
    return external_call["phx_gpu_memcpy_h2d", Int32](
        _optr(dst_handle), UInt64(dst_off), _u8_in(src_host_addr), UInt64(byte_len)
    )


def pal_gpu_memcpy_d2h(dst_host_addr: Int, src_handle: Int, src_off: Int, byte_len: Int) -> Int32:
    return external_call["phx_gpu_memcpy_d2h", Int32](
        _u8_out(dst_host_addr), _optr(src_handle), UInt64(src_off), UInt64(byte_len)
    )


def pal_gpu_dlpack_export_plane(
    gpu_buf_handle: Int, byte_offset: Int, dtype_code: UInt8, dtype_bits: UInt8,
    ndim: Int32, shape_addr: Int, strides_addr: Int, flags: UInt64 = 0,
) -> Int:
    return external_call["phx_gpu_dlpack_export_plane", Int](
        _optr(gpu_buf_handle), UInt64(byte_offset), dtype_code, dtype_bits, ndim,
        Pointer[Int64, ImmAnyOrigin](unsafe_from_address=shape_addr),
        Pointer[Int64, ImmAnyOrigin](unsafe_from_address=strides_addr),
        flags,
    )


def pal_gpu_exec_video_plan(
    plan_addr: Int, src_y_dev: UInt64, src_y_stride: Int32, src_u_dev: UInt64,
    src_u_stride: Int32, src_v_dev: UInt64, src_v_stride: Int32,
    dst_p0_dev: UInt64, dst_s0: Int32, dst_p1_dev: UInt64, dst_s1: Int32,
    dst_p2_dev: UInt64, dst_s2: Int32,
) -> Int32:
    return external_call["phx_gpu_exec_video_plan", Int32](
        OpaquePointer[ImmAnyOrigin](unsafe_from_address=plan_addr),
        src_y_dev, src_y_stride, src_u_dev, src_u_stride, src_v_dev, src_v_stride,
        dst_p0_dev, dst_s0, dst_p1_dev, dst_s1, dst_p2_dev, dst_s2,
    )


def pal_gpu_exec_nv12_plan(
    plan_addr: Int, src_y_dev: UInt64, src_uv_dev: UInt64, src_pitch: Int32,
    dst_y_dev: UInt64, dst_uv_dev: UInt64, dst_pitch: Int32,
) -> Int32:
    return external_call["phx_gpu_exec_nv12_plan", Int32](
        OpaquePointer[ImmAnyOrigin](unsafe_from_address=plan_addr),
        src_y_dev, src_uv_dev, src_pitch, dst_y_dev, dst_uv_dev, dst_pitch,
    )


# ==================== Clean-Room Software Codecs (AV1, H.264, Opus, FLAC) ====================


def pal_codec_caps() -> UInt32:
    return external_call["phx_codec_caps", UInt32]()


def pal_av1dec_open(threads: Int32) -> Int:
    return external_call["phx_av1dec_open", Int](threads)


def pal_av1dec_send(ctx: Int, data_addr: Int, size: UInt32, pts: Int64) -> Int32:
    return external_call["phx_av1dec_send", Int32](_optr(ctx), _u8_in(data_addr), size, pts)


def pal_av1dec_receive(ctx: Int, out_frame_addr: Int) -> Int32:
    return external_call["phx_av1dec_receive", Int32](_optr(ctx), _optr(out_frame_addr))


def pal_av1dec_close(ctx: Int):
    if ctx != 0:
        external_call["phx_av1dec_close", NoneType](_optr(ctx))


def pal_av1enc_open(
    width: Int32, height: Int32, fps_num: Int32, fps_den: Int32, preset: Int32,
    crf: Int32, keyint: Int32, threads: Int32, color_matrix: Int32, color_range: Int32,
) -> Int:
    return external_call["phx_av1enc_open", Int](
        width, height, fps_num, fps_den, preset, crf, keyint, threads, color_matrix, color_range
    )


def pal_av1enc_header(ctx: Int, out_ptr_addr: Int, out_size_addr: Int) -> Int32:
    return external_call["phx_av1enc_header", Int32](_optr(ctx), _optr(out_ptr_addr), _optr(out_size_addr))


def pal_av1enc_send(
    ctx: Int, y_addr: Int, y_stride: Int32, u_addr: Int, u_stride: Int32,
    v_addr: Int, v_stride: Int32, pts: Int64,
) -> Int32:
    return external_call["phx_av1enc_send", Int32](
        _optr(ctx), _u8_in(y_addr), y_stride, _u8_in(u_addr), u_stride, _u8_in(v_addr), v_stride, pts
    )


def pal_av1enc_flush(ctx: Int) -> Int32:
    return external_call["phx_av1enc_flush", Int32](_optr(ctx))


def pal_av1enc_receive(ctx: Int, draining: Int32, out_pkt_addr: Int) -> Int32:
    return external_call["phx_av1enc_receive", Int32](_optr(ctx), draining, _optr(out_pkt_addr))


def pal_av1enc_close(ctx: Int):
    if ctx != 0:
        external_call["phx_av1enc_close", NoneType](_optr(ctx))


def pal_h264dec_open(threads: Int32) -> Int:
    return external_call["phx_h264dec_open", Int](threads)


def pal_h264dec_decode(ctx: Int, data_addr: Int, size: UInt32, pts: Int64, out_frame_addr: Int) -> Int32:
    return external_call["phx_h264dec_decode", Int32](_optr(ctx), _u8_in(data_addr), size, pts, _optr(out_frame_addr))


def pal_h264dec_flush(ctx: Int, out_frame_addr: Int) -> Int32:
    return external_call["phx_h264dec_flush", Int32](_optr(ctx), _optr(out_frame_addr))


def pal_h264dec_close(ctx: Int):
    if ctx != 0:
        external_call["phx_h264dec_close", NoneType](_optr(ctx))


def pal_h264enc_open(
    width: Int32, height: Int32, fps_num: Int32, fps_den: Int32,
    bitrate_bps: Int32, keyint: Int32, threads: Int32,
) -> Int:
    return external_call["phx_h264enc_open", Int](
        width, height, fps_num, fps_den, bitrate_bps, keyint, threads
    )


def pal_h264enc_encode(
    ctx: Int, y_addr: Int, y_stride: Int32, u_addr: Int, u_stride: Int32,
    v_addr: Int, v_stride: Int32, pts: Int64, out_pkt_addr: Int,
) -> Int32:
    return external_call["phx_h264enc_encode", Int32](
        _optr(ctx), _u8_in(y_addr), y_stride, _u8_in(u_addr), u_stride,
        _u8_in(v_addr), v_stride, pts, _optr(out_pkt_addr),
    )


def pal_h264enc_close(ctx: Int):
    if ctx != 0:
        external_call["phx_h264enc_close", NoneType](_optr(ctx))


def pal_opusdec_open(sample_rate: Int32, channels: Int32) -> Int:
    return external_call["phx_opusdec_open", Int](sample_rate, channels)


def pal_opusdec_decode_f32(
    ctx: Int, pkt_addr: Int, pkt_size: UInt32, out_pcm_addr: Int, max_frame_size: Int32
) -> Int32:
    return external_call["phx_opusdec_decode_f32", Int32](
        _optr(ctx), _u8_in(pkt_addr), pkt_size,
        Pointer[Float32, MutAnyOrigin](unsafe_from_address=out_pcm_addr), max_frame_size,
    )


def pal_opusdec_close(ctx: Int):
    if ctx != 0:
        external_call["phx_opusdec_close", NoneType](_optr(ctx))


def pal_opusenc_open(sample_rate: Int32, channels: Int32, bitrate_bps: Int32) -> Int:
    return external_call["phx_opusenc_open", Int](sample_rate, channels, bitrate_bps)


def pal_opusenc_encode_f32(
    ctx: Int, pcm_addr: Int, frame_size: Int32, out_buf_addr: Int, max_out_bytes: Int32
) -> Int32:
    return external_call["phx_opusenc_encode_f32", Int32](
        _optr(ctx), Pointer[Float32, ImmAnyOrigin](unsafe_from_address=pcm_addr),
        frame_size, _u8_out(out_buf_addr), max_out_bytes,
    )


def pal_opusenc_lookahead(ctx: Int) -> Int32:
    return external_call["phx_opusenc_lookahead", Int32](_optr(ctx))


def pal_opusenc_close(ctx: Int):
    if ctx != 0:
        external_call["phx_opusenc_close", NoneType](_optr(ctx))


def pal_flac_encode_file(
    path: String, pcm_f32_addr: Int, num_samples: UInt64, sample_rate: Int32,
    channels: Int32, bits_per_sample: Int32, compression_level: Int32,
) -> Int32:
    var cpath = _alloc_cstr(path)
    if cpath == 0:
        return PHX_CODEC_ERR
    var rc = external_call["phx_flac_encode_file", Int32](
        _u8_in(cpath), Pointer[Float32, ImmAnyOrigin](unsafe_from_address=pcm_f32_addr),
        num_samples, sample_rate, channels, bits_per_sample, compression_level,
    )
    pal_free_aligned(cpath)
    return rc


def pal_flac_decode_file(path: String, out_flac_addr: Int) -> Int32:
    var cpath = _alloc_cstr(path)
    if cpath == 0:
        return PHX_CODEC_ERR
    var rc = external_call["phx_flac_decode_file", Int32](_u8_in(cpath), _optr(out_flac_addr))
    pal_free_aligned(cpath)
    return rc


def pal_flac_decode_mem(data_addr: Int, byte_len: UInt64, out_flac_addr: Int) -> Int32:
    return external_call["phx_flac_decode_mem", Int32](
        _u8_in(data_addr), byte_len, _optr(out_flac_addr)
    )


# ==================== Hardware Video Codecs (NVDEC / NVENC) ====================


def pal_nvcodec_caps() -> UInt32:
    return external_call["phx_nvcodec_caps", UInt32]()


def pal_nvcodec_last_error() -> String:
    return _cstr_to_string(external_call["phx_nvcodec_last_error", Int]())


def pal_nvdec_open(codec_id: Int32) -> Int:
    return external_call["phx_nvdec_open", Int](codec_id)


def pal_nvdec_send(ctx: Int, data_addr: Int, size: UInt32, pts: Int64, eos: Int32) -> Int32:
    return external_call["phx_nvdec_send", Int32](_optr(ctx), _u8_in(data_addr), size, pts, eos)


def pal_nvdec_map_vram(ctx: Int, out_frame_addr: Int) -> Int32:
    return external_call["phx_nvdec_map_vram", Int32](_optr(ctx), _optr(out_frame_addr))


def pal_nvdec_unmap_vram(ctx: Int, y_dev_ptr: UInt64):
    if ctx != 0 and y_dev_ptr != 0:
        external_call["phx_nvdec_unmap_vram", NoneType](_optr(ctx), y_dev_ptr)


def pal_nvdec_close(ctx: Int):
    if ctx != 0:
        external_call["phx_nvdec_close", NoneType](_optr(ctx))


def pal_nvenc_open(
    codec_id: Int32, width: Int32, height: Int32, fps_num: Int32, fps_den: Int32,
    bitrate_bps: Int32, keyint: Int32, preset: Int32,
) -> Int:
    return external_call["phx_nvenc_open", Int](
        codec_id, width, height, fps_num, fps_den, bitrate_bps, keyint, preset
    )


def pal_nvenc_input_y_dev(ctx: Int) -> UInt64:
    return external_call["phx_nvenc_input_y_dev", UInt64](_optr(ctx))


def pal_nvenc_input_uv_dev(ctx: Int) -> UInt64:
    return external_call["phx_nvenc_input_uv_dev", UInt64](_optr(ctx))


def pal_nvenc_input_pitch(ctx: Int) -> Int32:
    return external_call["phx_nvenc_input_pitch", Int32](_optr(ctx))


def pal_nvenc_encode_vram(ctx: Int, pts: Int64, out_pkt_addr: Int) -> Int32:
    return external_call["phx_nvenc_encode_vram", Int32](_optr(ctx), pts, _optr(out_pkt_addr))


def pal_nvenc_encode_host_yuv420(
    ctx: Int, y_addr: Int, y_stride: Int32, u_addr: Int, u_stride: Int32,
    v_addr: Int, v_stride: Int32, pts: Int64, out_pkt_addr: Int,
) -> Int32:
    return external_call["phx_nvenc_encode_host_yuv420", Int32](
        _optr(ctx), _u8_in(y_addr), y_stride, _u8_in(u_addr), u_stride,
        _u8_in(v_addr), v_stride, pts, _optr(out_pkt_addr),
    )


def pal_nvenc_close(ctx: Int):
    if ctx != 0:
        external_call["phx_nvenc_close", NoneType](_optr(ctx))


def pal_gpu_packed_rgb_to_nv12(
    src_rgb_dev: UInt64, src_bpp: Int32, is_bgr: Int32,
    out_matrix: Int32, out_range: Int32,
    dst_y_dev: UInt64, dst_uv_dev: UInt64, dst_pitch: Int32,
    width: Int32, height: Int32,
) -> Int32:
    return external_call["phx_gpu_packed_rgb_to_nv12", Int32](
        src_rgb_dev, src_bpp, is_bgr, out_matrix, out_range,
        dst_y_dev, dst_uv_dev, dst_pitch, width, height,
    )


def pal_gpu_nv12_pack_pitch(
    src_nv12_dev: UInt64, dst_y_dev: UInt64, dst_uv_dev: UInt64,
    dst_pitch: Int32, width: Int32, height: Int32,
) -> Int32:
    return external_call["phx_gpu_nv12_pack_pitch", Int32](
        src_nv12_dev, dst_y_dev, dst_uv_dev, dst_pitch, width, height
    )


# ==================== Streaming Pipe Reader & Signal Control ====================


def pal_install_signal_handlers():
    external_call["stolas_install_signal_handlers", NoneType]()


def pal_signal_stop_requested() -> Int32:
    return external_call["stolas_signal_stop_requested", Int32]()


def pal_signal_reset():
    external_call["stolas_signal_reset", NoneType]()


def pal_stream_open_read(path: String) -> Int32:
    var cpath = _alloc_cstr(path)
    if cpath == 0:
        return -1
    var fd: Int32 = -1
    var rc = external_call["stolas_stream_open_read", Int32](_u8_in(cpath), Pointer(to=fd))
    pal_free_aligned(cpath)
    return fd if rc == PHX_PAL_OK else -1


def pal_stream_read_exact(fd: Int32, dst_addr: Int, nbytes: Int64) -> Int64:
    return external_call["stolas_stream_read_exact", Int64](fd, _u8_out(dst_addr), nbytes)


def pal_stream_close_read(fd: Int32):
    external_call["stolas_stream_close_read", NoneType](fd)


# ==================== Cross-Vendor Vulkan Compute Backend ====================


def pal_vk_probe(out_info_addr: Int) -> Int32:
    return external_call["phx_vk_probe", Int32](_optr(out_info_addr))


def pal_vk_init() -> Int32:
    return external_call["phx_vk_init", Int32]()


def pal_vk_shutdown():
    external_call["phx_vk_shutdown", NoneType]()


def pal_vk_last_error() -> String:
    return _cstr_to_string(external_call["phx_vk_last_error", Int]())


def pal_vk_exec_video_plan_host(
    plan_addr: Int,
    src_y: Int, src_y_s: Int32, src_u: Int, src_u_s: Int32, src_v: Int, src_v_s: Int32,
    dst_0: Int, dst_s0: Int32, dst_1: Int, dst_s1: Int32, dst_2: Int, dst_s2: Int32,
    vram_iters: Int32 = 1,
) -> Int32:
    return external_call["phx_vk_exec_video_plan_host", Int32](
        _optr(plan_addr),
        _u8_in(src_y), src_y_s, _u8_in(src_u), src_u_s, _u8_in(src_v), src_v_s,
        _u8_out(dst_0), dst_s0, _u8_out(dst_1), dst_s1, _u8_out(dst_2), dst_s2,
        vram_iters,
    )
