"""Physically accurate linear-space Lanczos3/Bilinear GPU mipmap chain generator (sRGB + Normal-Map)."""
from std.memory import OpaquePointer

from std.benchmark import keep
from std.math import pow, sqrt
from phx_core import BufferRef, pal_pool_dispatch, pal_pool_init, pal_time_ns
from .resampler import FILTER_BILINEAR, FILTER_LANCZOS3, ResamplePlan1D

comptime MIP_FLAG_SRGB: UInt32 = 1
comptime MIP_FLAG_NORMAL_MAP: UInt32 = 2
comptime MIP_FLAG_PREMULT_ALPHA: UInt32 = 4


@always_inline
def srgb_u8_to_linear(v: Int) -> Float32:
    """Exact IEC 61966-2-1 sRGB [0..255] -> linear [0..1]."""
    var s = Float64(v) / 255.0
    if s <= 0.04045:
        return Float32(s / 12.92)
    return Float32(pow((s + 0.055) / 1.055, 2.4))


@always_inline
def linear_to_srgb_u8(v_in: Float32) -> UInt8:
    """Exact IEC 61966-2-1 linear [0..1] -> sRGB [0..255]."""
    var v = Float64(v_in)
    if v <= 0.0:
        return 0
    if v >= 1.0:
        return 255
    var s = 12.92 * v if v <= 0.0031308 else (1.055 * pow(v, 1.0 / 2.4) - 0.055)
    var q = Int(s * 255.0 + 0.5)
    if q < 0:
        return 0
    if q > 255:
        return 255
    return UInt8(q)


@always_inline
def _clamp_u8_unit(v: Float32) -> UInt8:
    if v <= 0.0:
        return 0
    if v >= 1.0:
        return 255
    return UInt8(Int(v * Float32(255.0) + Float32(0.5)))


def _build_srgb_lut() -> List[Float32]:
    var lut = List[Float32](length=256, fill=Float32(0.0))
    for i in range(256):
        lut[i] = srgb_u8_to_linear(i)
    return lut^


@fieldwise_init
struct _MipHorizCtx(Copyable, Movable, TrivialRegisterPassable):
    var src_addr: Int
    var tmp_addr: Int
    var src_w: Int
    var dst_w: Int
    var src_h: Int
    var max_taps: Int
    var starts_addr: Int
    var counts_addr: Int
    var weights_addr: Int


def _mip_horiz_worker(
    start_y: UInt32,
    end_y: UInt32,
    worker_id: UInt32,
    raw_ctx: OpaquePointer[MutUntrackedOrigin],
) abi("C"):
    _ = worker_id
    var ctx = raw_ctx.unsafe_bitcast[_MipHorizCtx]()[unsafe_offset=0]
    var src = Pointer[Float32, ImmAnyOrigin](unsafe_from_address=ctx.src_addr)
    var tmp = Pointer[Float32, MutUntrackedOrigin](unsafe_from_address=ctx.tmp_addr)
    var starts = Pointer[Int32, ImmAnyOrigin](unsafe_from_address=ctx.starts_addr)
    var counts = Pointer[Int32, ImmAnyOrigin](unsafe_from_address=ctx.counts_addr)
    var weights = Pointer[Float32, ImmAnyOrigin](unsafe_from_address=ctx.weights_addr)

    for y in range(Int(start_y), Int(end_y)):
        var srow = y * ctx.src_w * 4
        var drow = y * ctx.dst_w * 4
        for dx in range(ctx.dst_w):
            var st = Int(starts[unsafe_offset=dx])
            var cnt = Int(counts[unsafe_offset=dx])
            var wbase = dx * ctx.max_taps
            var acc = SIMD[DType.float32, 4](0.0)
            for k in range(cnt):
                var w = weights[unsafe_offset=wbase + k]
                var px = src.unsafe_offset(srow + (st + k) * 4).unsafe_load[width=4]()
                acc += px * w
            tmp.unsafe_offset(drow + dx * 4).unsafe_store(acc)


@fieldwise_init
struct _MipVertCtx(Copyable, Movable, TrivialRegisterPassable):
    var tmp_addr: Int
    var dst_addr: Int
    var dst_w: Int
    var dst_h: Int
    var max_taps: Int
    var starts_addr: Int
    var counts_addr: Int
    var weights_addr: Int
    var is_normal: Int


def _mip_vert_worker(
    start_y: UInt32,
    end_y: UInt32,
    worker_id: UInt32,
    raw_ctx: OpaquePointer[MutUntrackedOrigin],
) abi("C"):
    _ = worker_id
    var ctx = raw_ctx.unsafe_bitcast[_MipVertCtx]()[unsafe_offset=0]
    var tmp = Pointer[Float32, ImmAnyOrigin](unsafe_from_address=ctx.tmp_addr)
    var dst = Pointer[Float32, MutUntrackedOrigin](unsafe_from_address=ctx.dst_addr)
    var starts = Pointer[Int32, ImmAnyOrigin](unsafe_from_address=ctx.starts_addr)
    var counts = Pointer[Int32, ImmAnyOrigin](unsafe_from_address=ctx.counts_addr)
    var weights = Pointer[Float32, ImmAnyOrigin](unsafe_from_address=ctx.weights_addr)

    for dy in range(Int(start_y), Int(end_y)):
        var st = Int(starts[unsafe_offset=dy])
        var cnt = Int(counts[unsafe_offset=dy])
        var wbase = dy * ctx.max_taps
        var drow = dy * ctx.dst_w * 4
        for dx in range(ctx.dst_w):
            var acc = SIMD[DType.float32, 4](0.0)
            for k in range(cnt):
                var w = weights[unsafe_offset=wbase + k]
                var px = tmp.unsafe_offset(((st + k) * ctx.dst_w + dx) * 4).unsafe_load[width=4]()
                acc += px * w
            if ctx.is_normal != 0:
                var nx = Float64(acc[0])
                var ny = Float64(acc[1])
                var nz = Float64(acc[2])
                var len_sq = nx * nx + ny * ny + nz * nz
                if len_sq > 1e-12:
                    var inv = 1.0 / sqrt(len_sq)
                    acc[0] = Float32(nx * inv)
                    acc[1] = Float32(ny * inv)
                    acc[2] = Float32(nz * inv)
                else:
                    acc[0] = Float32(0.0)
                    acc[1] = Float32(0.0)
                    acc[2] = Float32(1.0)
            dst.unsafe_offset(drow + dx * 4).unsafe_store(acc)


def _downsample_linear_rgba_f32(
    src_addr: Int,
    src_w: Int,
    src_h: Int,
    dst_addr: Int,
    dst_w: Int,
    dst_h: Int,
    filter_kind: Int32,
    is_normal: Bool,
    threads: Int,
) raises:
    var plan_x = ResamplePlan1D(src_w, dst_w, filter_kind)
    var plan_y = ResamplePlan1D(src_h, dst_h, filter_kind)
    var tmp = List[Float32](length=dst_w * src_h * 4, fill=Float32(0.0))

    if threads != 1:
        _ = pal_pool_init(threads)

    var hctx = _MipHorizCtx(
        src_addr,
        Int(tmp.unsafe_ptr()),
        src_w,
        dst_w,
        src_h,
        plan_x.max_taps,
        Int(plan_x.starts.unsafe_ptr()),
        Int(plan_x.counts.unsafe_ptr()),
        Int(plan_x.weights.unsafe_ptr()),
    )
    pal_pool_dispatch(_mip_horiz_worker, Int(Pointer(to=hctx)), src_h, 8, threads)
    keep(hctx)
    keep(plan_x)

    var vctx = _MipVertCtx(
        Int(tmp.unsafe_ptr()),
        dst_addr,
        dst_w,
        dst_h,
        plan_y.max_taps,
        Int(plan_y.starts.unsafe_ptr()),
        Int(plan_y.counts.unsafe_ptr()),
        Int(plan_y.weights.unsafe_ptr()),
        1 if is_normal else 0,
    )
    pal_pool_dispatch(_mip_vert_worker, Int(Pointer(to=vctx)), dst_h, 8, threads)
    keep(vctx)
    keep(plan_y)
    keep(tmp)


struct MipChain(Movable):
    """Complete generated mipmap chain in RGBA8 plus verified accuracy/energy diagnostics."""

    var widths: List[Int]
    var heights: List[Int]
    var levels: List[BufferRef]
    var base_mean_linear: Float64
    var tail_mean_linear: Float64
    var max_normal_len_err: Float64
    var elapsed_ms: Float64

    def __init__(out self):
        self.widths = List[Int]()
        self.heights = List[Int]()
        self.levels = List[BufferRef]()
        self.base_mean_linear = 0.0
        self.tail_mean_linear = 0.0
        self.max_normal_len_err = 0.0
        self.elapsed_ms = 0.0

    def __init__(out self, *, deinit move: Self):
        self.widths = move.widths^
        self.heights = move.heights^
        self.levels = move.levels^
        self.base_mean_linear = move.base_mean_linear
        self.tail_mean_linear = move.tail_mean_linear
        self.max_normal_len_err = move.max_normal_len_err
        self.elapsed_ms = move.elapsed_ms


def _encode_linear_to_u8(
    lin_addr: Int,
    num_pixels: Int,
    srgb: Bool,
    normal_map: Bool,
    premult_alpha: Bool,
    dst_addr: Int,
) -> Tuple[Float64, Float64]:
    """Encodes linear Float32 RGBA to RGBA8; returns (mean_linear_luma, max_normal_len_err)."""
    var src = Pointer[Float32, ImmAnyOrigin](unsafe_from_address=lin_addr)
    var dst = Pointer[UInt8, MutUntrackedOrigin](unsafe_from_address=dst_addr)
    var sum_luma: Float64 = 0.0
    var max_nerr: Float64 = 0.0

    for i in range(num_pixels):
        var off = i * 4
        var r = src[unsafe_offset=off]
        var g = src[unsafe_offset=off + 1]
        var b = src[unsafe_offset=off + 2]
        var a = src[unsafe_offset=off + 3]

        if normal_map:
            var nr = _clamp_u8_unit(r * Float32(0.5) + Float32(0.5))
            var ng = _clamp_u8_unit(g * Float32(0.5) + Float32(0.5))
            var nb = _clamp_u8_unit(b * Float32(0.5) + Float32(0.5))
            dst[unsafe_offset=off] = nr
            dst[unsafe_offset=off + 1] = ng
            dst[unsafe_offset=off + 2] = nb
            dst[unsafe_offset=off + 3] = _clamp_u8_unit(a)
            # Measure quantized unit-vector length error after 8-bit encoding.
            var qx = (Float64(nr) / 255.0) * 2.0 - 1.0
            var qy = (Float64(ng) / 255.0) * 2.0 - 1.0
            var qz = (Float64(nb) / 255.0) * 2.0 - 1.0
            var nerr = sqrt(qx * qx + qy * qy + qz * qz) - 1.0
            if nerr < 0.0:
                nerr = -nerr
            if nerr > max_nerr:
                max_nerr = nerr
            sum_luma += qz
        else:
            var er = r
            var eg = g
            var eb = b
            if premult_alpha and a > Float32(1e-5):
                var inv_a = Float32(1.0) / a
                er = r * inv_a
                eg = g * inv_a
                eb = b * inv_a
            # Clamp small Lanczos3 ringing undershoots/overshoots cleanly to [0, 1].
            if er < 0.0: er = 0.0
            elif er > 1.0: er = 1.0
            if eg < 0.0: eg = 0.0
            elif eg > 1.0: eg = 1.0
            if eb < 0.0: eb = 0.0
            elif eb > 1.0: eb = 1.0
            sum_luma += 0.2126 * Float64(er) + 0.7152 * Float64(eg) + 0.0722 * Float64(eb)
            if srgb:
                dst[unsafe_offset=off] = linear_to_srgb_u8(er)
                dst[unsafe_offset=off + 1] = linear_to_srgb_u8(eg)
                dst[unsafe_offset=off + 2] = linear_to_srgb_u8(eb)
            else:
                dst[unsafe_offset=off] = _clamp_u8_unit(er)
                dst[unsafe_offset=off + 1] = _clamp_u8_unit(eg)
                dst[unsafe_offset=off + 2] = _clamp_u8_unit(eb)
            dst[unsafe_offset=off + 3] = _clamp_u8_unit(a)

    var mean_l = sum_luma / Float64(num_pixels) if num_pixels > 0 else 0.0
    return (mean_l, max_nerr)


def generate_mipchain_rgba8(
    base_rgba_addr: Int,
    width: Int,
    height: Int,
    filter_kind: Int32 = FILTER_LANCZOS3,
    srgb: Bool = True,
    normal_map: Bool = False,
    premultiply_alpha: Bool = False,
    max_levels: Int = 0,
    threads: Int = 0,
) raises -> MipChain:
    """Generates a complete linear-space mipmap chain from an RGBA8 base texture.

    Color textures convert sRGB -> linear once, downsample via separable Lanczos3/Bilinear in
    linear Float32 space across all levels, and re-encode to sRGB (conserving linear energy).
    Normal maps filter in [-1, 1] linear space and renormalize every texel to unit length.
    """
    if width <= 0 or height <= 0:
        raise Error("generate_mipchain_rgba8 requires positive width and height")

    var t0 = pal_time_ns()
    var lut = _build_srgb_lut()
    var use_srgb = srgb and (not normal_map)

    # Decode base level into linear Float32 RGBA once.
    var cur_w = width
    var cur_h = height
    var cur_lin = List[Float32](length=cur_w * cur_h * 4, fill=Float32(0.0))
    var src_u8 = Pointer[UInt8, ImmAnyOrigin](unsafe_from_address=base_rgba_addr)
    var inv255 = Float32(1.0 / 255.0)
    for i in range(cur_w * cur_h):
        var off = i * 4
        var r8 = Int(src_u8[unsafe_offset=off])
        var g8 = Int(src_u8[unsafe_offset=off + 1])
        var b8 = Int(src_u8[unsafe_offset=off + 2])
        var a = Float32(src_u8[unsafe_offset=off + 3]) * inv255
        if normal_map:
            var nx = Float64(r8) * (2.0 / 255.0) - 1.0
            var ny = Float64(g8) * (2.0 / 255.0) - 1.0
            var nz = Float64(b8) * (2.0 / 255.0) - 1.0
            var l2 = nx * nx + ny * ny + nz * nz
            if l2 > 1e-12:
                var inv = 1.0 / sqrt(l2)
                nx *= inv
                ny *= inv
                nz *= inv
            cur_lin[off] = Float32(nx)
            cur_lin[off + 1] = Float32(ny)
            cur_lin[off + 2] = Float32(nz)
            cur_lin[off + 3] = a
        else:
            var rl = lut[r8] if use_srgb else (Float32(r8) * inv255)
            var gl = lut[g8] if use_srgb else (Float32(g8) * inv255)
            var bl = lut[b8] if use_srgb else (Float32(b8) * inv255)
            if premultiply_alpha:
                rl *= a
                gl *= a
                bl *= a
            cur_lin[off] = rl
            cur_lin[off + 1] = gl
            cur_lin[off + 2] = bl
            cur_lin[off + 3] = a
    keep(lut)

    var chain = MipChain()
    var lvl = 0
    while True:
        var out_buf = BufferRef(cur_w * cur_h * 4)
        var stats = _encode_linear_to_u8(
            Int(cur_lin.unsafe_ptr()),
            cur_w * cur_h,
            use_srgb,
            normal_map,
            premultiply_alpha,
            out_buf.data_addr(),
        )
        if lvl == 0:
            chain.base_mean_linear = stats[0]
        chain.tail_mean_linear = stats[0]
        if stats[1] > chain.max_normal_len_err:
            chain.max_normal_len_err = stats[1]

        chain.widths.append(cur_w)
        chain.heights.append(cur_h)
        chain.levels.append(out_buf^)
        lvl += 1

        if (max_levels > 0 and lvl >= max_levels) or (cur_w == 1 and cur_h == 1):
            break

        var next_w = cur_w // 2 if cur_w > 1 else 1
        var next_h = cur_h // 2 if cur_h > 1 else 1
        var next_lin = List[Float32](length=next_w * next_h * 4, fill=Float32(0.0))
        _downsample_linear_rgba_f32(
            Int(cur_lin.unsafe_ptr()),
            cur_w,
            cur_h,
            Int(next_lin.unsafe_ptr()),
            next_w,
            next_h,
            filter_kind,
            normal_map,
            threads,
        )
        keep(cur_lin)
        cur_lin = next_lin^
        cur_w = next_w
        cur_h = next_h

    chain.elapsed_ms = Float64(pal_time_ns() - t0) / 1e6
    return chain^
