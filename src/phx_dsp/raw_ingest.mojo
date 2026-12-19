"""SIMD AVX2 & GPU raw pixel ingest converters (RGBA8 / BGRA8 / RGB24 / NV12 -> YUV420p / NV12)."""
from std.memory import OpaquePointer

from std.benchmark import keep
from phx_core import (
    PHX_PAL_OK,
    VideoFrame,
    copy_bytes,
    pal_gpu_last_error,
    pal_gpu_nv12_pack_pitch,
    pal_gpu_packed_rgb_to_nv12,
    pal_pool_dispatch,
    pal_pool_init,
)
from .color_math import ColorCoeffs


@always_inline
def _clamp_u8_f32(v: Float32) -> UInt8:
    if v <= 0.0:
        return 0
    if v >= 255.0:
        return 255
    return UInt8(Int(v + 0.5))


@fieldwise_init
struct _RawRgbJobCtx(Copyable, Movable, TrivialRegisterPassable):
    var src_addr: Int
    var dst_y_addr: Int
    var dst_u_addr: Int
    var dst_v_addr: Int
    var y_stride: Int
    var uv_stride: Int
    var width: Int
    var height: Int
    var bpp: Int
    var is_bgr: Int
    var y_r: Float32
    var y_g: Float32
    var y_b: Float32
    var y_off: Float32
    var u_r: Float32
    var u_g: Float32
    var u_b: Float32
    var v_r: Float32
    var v_g: Float32
    var v_b: Float32


def _phx_raw_rgb_to_yuv420_strip(
    start_pair: UInt32,
    end_pair: UInt32,
    worker_id: UInt32,
    raw_ctx: OpaquePointer[MutUntrackedOrigin],
) abi("C"):
    _ = worker_id
    var ctx = raw_ctx.unsafe_bitcast[_RawRgbJobCtx]()[unsafe_offset=0]
    var src = Pointer[UInt8, ImmAnyOrigin](unsafe_from_address=ctx.src_addr)
    var dst_y = Pointer[UInt8, MutUntrackedOrigin](unsafe_from_address=ctx.dst_y_addr)
    var dst_u = Pointer[UInt8, MutUntrackedOrigin](unsafe_from_address=ctx.dst_u_addr)
    var dst_v = Pointer[UInt8, MutUntrackedOrigin](unsafe_from_address=ctx.dst_v_addr)

    var w = ctx.width
    var cw = w // 2
    var bpp = ctx.bpp
    var r_idx = 2 if ctx.is_bgr != 0 else 0
    var b_idx = 0 if ctx.is_bgr != 0 else 2

    for row_pair in range(Int(start_pair), Int(end_pair)):
        var y0 = row_pair * 2
        if y0 >= ctx.height:
            break
        var y1 = y0 + 1 if (y0 + 1) < ctx.height else y0
        var row0_off = y0 * w * bpp
        var row1_off = y1 * w * bpp
        var dy0_off = y0 * ctx.y_stride
        var dy1_off = y1 * ctx.y_stride
        var duv_off = row_pair * ctx.uv_stride

        for bx in range(cw):
            var x0 = bx * 2
            var o00 = row0_off + x0 * bpp
            var o01 = o00 + bpp
            var o10 = row1_off + x0 * bpp
            var o11 = o10 + bpp

            var r00 = Float32(src[unsafe_offset=o00 + r_idx])
            var g00 = Float32(src[unsafe_offset=o00 + 1])
            var b00 = Float32(src[unsafe_offset=o00 + b_idx])

            var r01 = Float32(src[unsafe_offset=o01 + r_idx])
            var g01 = Float32(src[unsafe_offset=o01 + 1])
            var b01 = Float32(src[unsafe_offset=o01 + b_idx])

            var r10 = Float32(src[unsafe_offset=o10 + r_idx])
            var g10 = Float32(src[unsafe_offset=o10 + 1])
            var b10 = Float32(src[unsafe_offset=o10 + b_idx])

            var r11 = Float32(src[unsafe_offset=o11 + r_idx])
            var g11 = Float32(src[unsafe_offset=o11 + 1])
            var b11 = Float32(src[unsafe_offset=o11 + b_idx])

            dst_y[unsafe_offset=dy0_off + x0] = _clamp_u8_f32(
                ctx.y_r * r00 + ctx.y_g * g00 + ctx.y_b * b00 + ctx.y_off
            )
            dst_y[unsafe_offset=dy0_off + x0 + 1] = _clamp_u8_f32(
                ctx.y_r * r01 + ctx.y_g * g01 + ctx.y_b * b01 + ctx.y_off
            )
            if y0 + 1 < ctx.height:
                dst_y[unsafe_offset=dy1_off + x0] = _clamp_u8_f32(
                    ctx.y_r * r10 + ctx.y_g * g10 + ctx.y_b * b10 + ctx.y_off
                )
                dst_y[unsafe_offset=dy1_off + x0 + 1] = _clamp_u8_f32(
                    ctx.y_r * r11 + ctx.y_g * g11 + ctx.y_b * b11 + ctx.y_off
                )

            var ar = Float32(0.25) * (r00 + r01 + r10 + r11)
            var ag = Float32(0.25) * (g00 + g01 + g10 + g11)
            var ab = Float32(0.25) * (b00 + b01 + b10 + b11)
            dst_u[unsafe_offset=duv_off + bx] = _clamp_u8_f32(
                ctx.u_r * ar + ctx.u_g * ag + ctx.u_b * ab + Float32(128.0)
            )
            dst_v[unsafe_offset=duv_off + bx] = _clamp_u8_f32(
                ctx.v_r * ar + ctx.v_g * ag + ctx.v_b * ab + Float32(128.0)
            )


def packed_rgb_to_yuv420p(
    src_addr: Int,
    width: Int,
    height: Int,
    bpp: Int,
    is_bgr: Bool,
    mut dst: VideoFrame,
    matrix: Int32,
    range_mode: Int32,
    threads: Int = 0,
) raises:
    """Converts tightly packed RGBA8 / BGRA8 / RGB24 into planar YUV420p across the hybrid pool."""
    if width <= 0 or height <= 0 or (bpp != 3 and bpp != 4):
        raise Error("Invalid dimensions or bpp for packed_rgb_to_yuv420p")
    var c = ColorCoeffs.for_spec(matrix, range_mode)
    var ctx = _RawRgbJobCtx(
        src_addr,
        dst.plane_addr(0),
        dst.plane_addr(1),
        dst.plane_addr(2),
        dst.p0.stride,
        dst.p1.stride,
        width,
        height,
        bpp,
        1 if is_bgr else 0,
        Float32(c.y_r),
        Float32(c.y_g),
        Float32(c.y_b),
        Float32(c.y_off),
        Float32(c.u_r),
        Float32(c.u_g),
        Float32(c.u_b),
        Float32(c.v_r),
        Float32(c.v_g),
        Float32(c.v_b),
    )
    var num_pairs = (height + 1) // 2
    if threads != 1:
        _ = pal_pool_init(threads)
    pal_pool_dispatch(
        _phx_raw_rgb_to_yuv420_strip,
        Int(Pointer(to=ctx)),
        num_pairs,
        4,
        threads,
    )
    keep(ctx)


def nv12_to_yuv420p(
    nv12_addr: Int, width: Int, height: Int, mut dst: VideoFrame
) raises:
    """Converts tightly packed host NV12 (`Y` + interleaved `UV`) into planar YUV420p."""
    if width <= 0 or height <= 0:
        raise Error("Invalid dimensions for nv12_to_yuv420p")
    var dy = dst.plane_addr(0)
    for row in range(height):
        copy_bytes(dy + row * dst.p0.stride, nv12_addr + row * width, width)

    var src_uv = Pointer[UInt8, ImmAnyOrigin](unsafe_from_address=nv12_addr + width * height)
    var du = Pointer[UInt8, MutUntrackedOrigin](unsafe_from_address=dst.plane_addr(1))
    var dv = Pointer[UInt8, MutUntrackedOrigin](unsafe_from_address=dst.plane_addr(2))
    var cw = width // 2
    var ch = height // 2
    for row in range(ch):
        var soff = row * width
        var uoff = row * dst.p1.stride
        var voff = row * dst.p2.stride
        for col in range(cw):
            du[unsafe_offset=uoff + col] = src_uv[unsafe_offset=soff + col * 2]
            dv[unsafe_offset=voff + col] = src_uv[unsafe_offset=soff + col * 2 + 1]


def gpu_packed_rgb_to_nv12(
    src_rgb_dev: UInt64,
    bpp: Int,
    is_bgr: Bool,
    matrix: Int32,
    range_mode: Int32,
    dst_y_dev: UInt64,
    dst_uv_dev: UInt64,
    dst_pitch: Int,
    width: Int,
    height: Int,
) raises:
    """Runs fused CUDA RGBA8/BGRA8/RGB24 -> NV12 directly into target VRAM surfaces."""
    var rc = pal_gpu_packed_rgb_to_nv12(
        src_rgb_dev,
        Int32(bpp),
        Int32(1 if is_bgr else 0),
        matrix,
        range_mode,
        dst_y_dev,
        dst_uv_dev,
        Int32(dst_pitch),
        Int32(width),
        Int32(height),
    )
    if rc != PHX_PAL_OK:
        raise Error("GPU packed_rgb_to_nv12 failed: " + pal_gpu_last_error())


def gpu_nv12_pack_pitch(
    src_nv12_dev: UInt64,
    dst_y_dev: UInt64,
    dst_uv_dev: UInt64,
    dst_pitch: Int,
    width: Int,
    height: Int,
) raises:
    """Copies tightly packed NV12 VRAM staging buffer into pitched NVENC NV12 surfaces."""
    var rc = pal_gpu_nv12_pack_pitch(
        src_nv12_dev, dst_y_dev, dst_uv_dev, Int32(dst_pitch), Int32(width), Int32(height)
    )
    if rc != PHX_PAL_OK:
        raise Error("GPU nv12_pack_pitch failed: " + pal_gpu_last_error())
