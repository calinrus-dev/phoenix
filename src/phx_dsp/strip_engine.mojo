"""L1-resident strip-streaming fused video SIMD engine with persistent per-worker ring buffers."""
from std.memory import OpaquePointer

from std.benchmark import keep
from phx_core import (
    BufferRef,
    PIX_RGBA,
    PIX_YUV420P,
    VideoFrame,
    pal_cpu_count,
    pal_pool_dispatch,
)
from .color_math import (
    AffineRgb3x4,
    ColorCoeffs,
    FixedYuvCoeffs,
    GammaLut,
    yuv_to_rgb_i16_simd,
)
from .pixel_ops import (
    decode_grade_row_f32,
    h_resample_row_f32,
    h_resample_row_f32_blocked,
    store_rgb_pair_to_yuv420p,
    store_rgb_row_packed,
    upsample_chroma_row_mpeg2,
)
from .resampler import ResamplePlan1D

comptime STRIP_W: Int = 256
comptime RING_SLOTS: Int = 32
comptime MAX_WORKERS: Int = 64


@fieldwise_init
struct _YuvToRgb24Ctx(Copyable, Movable, TrivialRegisterPassable):
    var y_addr: Int
    var u_addr: Int
    var v_addr: Int
    var y_stride: Int
    var uv_stride: Int
    var dst_addr: Int
    var dst_stride: Int
    var width: Int
    var height: Int
    var scratch_base: Int
    var worker_scratch_bytes: Int
    var fixed: FixedYuvCoeffs


def _yuv420p_to_rgb24_worker(
    start_row: UInt32,
    end_row: UInt32,
    worker_id: UInt32,
    raw_ctx: OpaquePointer[MutUntrackedOrigin],
) abi("C"):
    var ctx = raw_ctx.unsafe_bitcast[_YuvToRgb24Ctx]()[unsafe_offset=0]
    var w = ctx.width
    var uv_w = w >> 1
    var uv_h = ctx.height >> 1

    var row_aligned = (w + 63) & ~63
    var wid = Int(worker_id) & (MAX_WORKERS - 1)
    var scratch_addr = ctx.scratch_base + wid * ctx.worker_scratch_bytes
    var u_up = Pointer[UInt8, MutUntrackedOrigin](unsafe_from_address=scratch_addr)
    var v_up = Pointer[UInt8, MutUntrackedOrigin](unsafe_from_address=scratch_addr + row_aligned)

    var y_base = Pointer[UInt8, ImmAnyOrigin](unsafe_from_address=ctx.y_addr)
    var u_base = Pointer[UInt8, ImmAnyOrigin](unsafe_from_address=ctx.u_addr)
    var v_base = Pointer[UInt8, ImmAnyOrigin](unsafe_from_address=ctx.v_addr)
    var dst_base = Pointer[UInt8, MutUntrackedOrigin](unsafe_from_address=ctx.dst_addr)

    for row in range(Int(start_row), Int(end_row)):
        var cy = row >> 1
        var nbr_cy = cy - 1 if (row & 1) == 0 else cy + 1
        if nbr_cy < 0:
            nbr_cy = 0
        if nbr_cy >= uv_h:
            nbr_cy = uv_h - 1

        upsample_chroma_row_mpeg2(
            u_base.unsafe_offset(cy * ctx.uv_stride),
            u_base.unsafe_offset(nbr_cy * ctx.uv_stride),
            uv_w,
            u_up,
            w,
        )
        upsample_chroma_row_mpeg2(
            v_base.unsafe_offset(cy * ctx.uv_stride),
            v_base.unsafe_offset(nbr_cy * ctx.uv_stride),
            uv_w,
            v_up,
            w,
        )

        var y_row = y_base.unsafe_offset(row * ctx.y_stride)
        var d_row = dst_base.unsafe_offset(row * ctx.dst_stride)
        var u_ro = Pointer[UInt8, ImmAnyOrigin](unsafe_from_address=Int(u_up))
        var v_ro = Pointer[UInt8, ImmAnyOrigin](unsafe_from_address=Int(v_up))

        var x = 0
        while x + 16 <= w:
            var yv = y_row.unsafe_offset(x).unsafe_load[width=16]()
            var uv = u_ro.unsafe_offset(x).unsafe_load[width=16]()
            var vv = v_ro.unsafe_offset(x).unsafe_load[width=16]()
            var rgb = yuv_to_rgb_i16_simd[16](yv, uv, vv, ctx.fixed)
            var r = rgb[0]
            var g = rgb[1]
            var b = rgb[2]
            var base3 = x * 3
            comptime for k in range(16):
                d_row[unsafe_offset = base3 + k * 3 + 0] = r[k]
                d_row[unsafe_offset = base3 + k * 3 + 1] = g[k]
                d_row[unsafe_offset = base3 + k * 3 + 2] = b[k]
            x += 16

        while x < w:
            var rgb1 = yuv_to_rgb_i16_simd[1](
                SIMD[DType.uint8, 1](y_row[unsafe_offset=x]),
                SIMD[DType.uint8, 1](u_ro[unsafe_offset=x]),
                SIMD[DType.uint8, 1](v_ro[unsafe_offset=x]),
                ctx.fixed,
            )
            d_row[unsafe_offset = x * 3 + 0] = rgb1[0][0]
            d_row[unsafe_offset = x * 3 + 1] = rgb1[1][0]
            d_row[unsafe_offset = x * 3 + 2] = rgb1[2][0]
            x += 1


def yuv420p_to_rgb24_fast(
    y_addr: Int,
    y_stride: Int,
    u_addr: Int,
    v_addr: Int,
    uv_stride: Int,
    dst_addr: Int,
    dst_stride: Int,
    width: Int,
    height: Int,
    matrix: Int32,
    color_range: Int32,
    threads: Int = 0,
):
    """Multi-threaded overflow-proof Int16 AVX2 YUV420p -> RGB24 with zero per-grain malloc."""
    var n_workers = 1 if threads == 1 else pal_cpu_count()
    if n_workers > MAX_WORKERS:
        n_workers = MAX_WORKERS
    var per_worker = ((width + 63) & ~63) * 2
    try:
        var scratch = BufferRef(per_worker * n_workers, 64, False)
        var ctx = _YuvToRgb24Ctx(
            y_addr,
            u_addr,
            v_addr,
            y_stride,
            uv_stride,
            dst_addr,
            dst_stride,
            width,
            height,
            scratch.data_addr(),
            per_worker,
            FixedYuvCoeffs.for_spec(matrix, color_range),
        )
        pal_pool_dispatch(
            _yuv420p_to_rgb24_worker,
            Int(Pointer(to=ctx)),
            height,
            24,
            threads,
        )
        keep(ctx)
        keep(scratch)
    except:
        return


struct FusedVideoPlan(Copyable, Movable):
    """Compiled single-pass fused video stage with persistent per-worker scratch & ring buffers."""

    var crop_x: Int
    var crop_y: Int
    var crop_w: Int
    var crop_h: Int
    var dst_w: Int
    var dst_h: Int
    var src_matrix: Int32
    var src_range: Int32
    var dst_matrix: Int32
    var dst_range: Int32
    var dst_pix_fmt: Int32
    var filter_kind: Int32
    var do_scale: Bool
    var affine: AffineRgb3x4
    var gamma_lut: GammaLut
    var h_plan: ResamplePlan1D
    var v_plan: ResamplePlan1D
    var worker_scratch: BufferRef
    var worker_stride_bytes: Int
    var ring_tags: BufferRef
    var frame_gen: Int64

    def __init__(
        out self,
        crop_x: Int,
        crop_y: Int,
        crop_w: Int,
        crop_h: Int,
        dst_w: Int,
        dst_h: Int,
        src_matrix: Int32,
        src_range: Int32,
        dst_matrix: Int32,
        dst_range: Int32,
        dst_pix_fmt: Int32,
        filter_kind: Int32,
        affine: AffineRgb3x4,
        var gamma_lut: GammaLut,
    ) raises:
        self.crop_x = crop_x
        self.crop_y = crop_y
        self.crop_w = crop_w
        self.crop_h = crop_h
        self.dst_w = dst_w
        self.dst_h = dst_h
        self.src_matrix = src_matrix
        self.src_range = src_range
        self.dst_matrix = dst_matrix
        self.dst_range = dst_range
        self.dst_pix_fmt = dst_pix_fmt
        self.filter_kind = filter_kind
        self.do_scale = (crop_w != dst_w) or (crop_h != dst_h)
        self.affine = affine
        self.gamma_lut = gamma_lut^
        if self.do_scale:
            self.h_plan = ResamplePlan1D(crop_w, dst_w, filter_kind)
            self.v_plan = ResamplePlan1D(crop_h, dst_h, filter_kind)
        else:
            self.h_plan = ResamplePlan1D()
            self.v_plan = ResamplePlan1D()

        var uv_row_bytes = (crop_w + 63) & ~63
        # Add +32 floats right guard for branchless 8/16-wide SIMD horizontal resampling!
        var src_f32_stride = ((crop_w + 32) + 15) & ~15
        var dst_f32_stride = (dst_w + 15) & ~15
        var per_worker: Int
        if self.do_scale:
            var ring_row_f32s = dst_f32_stride * 3
            per_worker = (
                uv_row_bytes * 2
                + src_f32_stride * 12
                + dst_f32_stride * 24
                + RING_SLOTS * ring_row_f32s * 4
            )
        else:
            per_worker = uv_row_bytes * 2 + src_f32_stride * 24
        per_worker = (per_worker + 63) & ~63

        var n_workers = pal_cpu_count()
        if n_workers > MAX_WORKERS:
            n_workers = MAX_WORKERS
        self.worker_stride_bytes = per_worker
        self.worker_scratch = BufferRef(per_worker * n_workers, 64, True)
        # Per-worker ring tags: Int64 encoded as (frame_gen << 20) | sy (0 resets needed!)
        self.ring_tags = BufferRef(n_workers * RING_SLOTS * 8, 64, True)
        self.frame_gen = 1


@fieldwise_init
struct _FusedCtx(Copyable, Movable, TrivialRegisterPassable):
    var src_y: Int
    var src_u: Int
    var src_v: Int
    var src_y_stride: Int
    var src_uv_stride: Int
    var src_w: Int
    var src_h: Int
    var dst_p0: Int
    var dst_p1: Int
    var dst_p2: Int
    var dst_s0: Int
    var dst_s1: Int
    var dst_w: Int
    var dst_h: Int
    var dst_pix_fmt: Int32
    var do_scale: Bool
    var sc: ColorCoeffs
    var dc: ColorCoeffs
    var affine: AffineRgb3x4
    var gamma_active: Bool
    var gamma_val: Float32
    var clamp_min: Float32
    var clamp_max: Float32
    var h_max_taps: Int
    var h_starts: Int
    var h_counts: Int
    var h_weights: Int
    var h_has_blocks: Bool
    var h_num_blocks: Int
    var h_blk_starts: Int
    var h_blk_spans: Int
    var h_blk_offsets: Int
    var h_blk_weights: Int
    var v_max_taps: Int
    var v_starts: Int
    var v_counts: Int
    var v_weights: Int
    var scratch_base: Int
    var worker_stride_bytes: Int
    var ring_tags_base: Int
    var frame_gen_key: Int64


def _fused_worker(
    start_pair: UInt32,
    end_pair: UInt32,
    worker_id: UInt32,
    raw_ctx: OpaquePointer[MutUntrackedOrigin],
) abi("C"):
    var c = raw_ctx.unsafe_bitcast[_FusedCtx]()[unsafe_offset=0]
    var src_w = c.src_w
    var src_h = c.src_h
    var dst_w = c.dst_w
    var src_uv_h = src_h >> 1

    var src_y_base = Pointer[UInt8, ImmAnyOrigin](unsafe_from_address=c.src_y)
    var src_u_base = Pointer[UInt8, ImmAnyOrigin](unsafe_from_address=c.src_u if c.src_u != 0 else c.src_y)
    var src_v_base = Pointer[UInt8, ImmAnyOrigin](unsafe_from_address=c.src_v if c.src_v != 0 else c.src_y)
    var dst_p0 = Pointer[UInt8, MutUntrackedOrigin](unsafe_from_address=c.dst_p0)
    var dst_p1 = Pointer[UInt8, MutUntrackedOrigin](unsafe_from_address=c.dst_p1 if c.dst_p1 != 0 else c.dst_p0)
    var dst_p2 = Pointer[UInt8, MutUntrackedOrigin](unsafe_from_address=c.dst_p2 if c.dst_p2 != 0 else c.dst_p0)

    var uv_row_bytes = (src_w + 63) & ~63
    var src_f32_stride = ((src_w + 32) + 15) & ~15
    var dst_f32_stride = (dst_w + 15) & ~15

    var wid = Int(worker_id) & (MAX_WORKERS - 1)
    var mem = c.scratch_base + wid * c.worker_stride_bytes

    if not c.do_scale:
        var u_up = Pointer[UInt8, MutUntrackedOrigin](unsafe_from_address=mem)
        var v_up = Pointer[UInt8, MutUntrackedOrigin](unsafe_from_address=mem + uv_row_bytes)
        var fb = mem + uv_row_bytes * 2
        var r0 = Pointer[Float32, MutUntrackedOrigin](unsafe_from_address=fb)
        var g0 = Pointer[Float32, MutUntrackedOrigin](unsafe_from_address=fb + src_f32_stride * 4)
        var b0 = Pointer[Float32, MutUntrackedOrigin](unsafe_from_address=fb + src_f32_stride * 8)
        var r1 = Pointer[Float32, MutUntrackedOrigin](unsafe_from_address=fb + src_f32_stride * 12)
        var g1 = Pointer[Float32, MutUntrackedOrigin](unsafe_from_address=fb + src_f32_stride * 16)
        var b1 = Pointer[Float32, MutUntrackedOrigin](unsafe_from_address=fb + src_f32_stride * 20)

        for pair in range(Int(start_pair), Int(end_pair)):
            var row0 = pair * 2
            var row1 = row0 + 1
            var prev_cy = pair - 1 if pair > 0 else 0
            var next_cy = pair + 1 if pair + 1 < src_uv_h else src_uv_h - 1

            decode_grade_row_f32(
                src_y_base.unsafe_offset(row0 * c.src_y_stride),
                src_u_base.unsafe_offset(pair * c.src_uv_stride),
                src_u_base.unsafe_offset(prev_cy * c.src_uv_stride),
                src_v_base.unsafe_offset(pair * c.src_uv_stride),
                src_v_base.unsafe_offset(prev_cy * c.src_uv_stride),
                u_up, v_up, r0, g0, b0, src_w, c.sc, c.affine, c.gamma_active, c.gamma_val, c.clamp_min, c.clamp_max,
            )
            decode_grade_row_f32(
                src_y_base.unsafe_offset(row1 * c.src_y_stride),
                src_u_base.unsafe_offset(pair * c.src_uv_stride),
                src_u_base.unsafe_offset(next_cy * c.src_uv_stride),
                src_v_base.unsafe_offset(pair * c.src_uv_stride),
                src_v_base.unsafe_offset(next_cy * c.src_uv_stride),
                u_up, v_up, r1, g1, b1, src_w, c.sc, c.affine, c.gamma_active, c.gamma_val, c.clamp_min, c.clamp_max,
            )

            var r0_ro = Pointer[Float32, ImmAnyOrigin](unsafe_from_address=Int(r0))
            var g0_ro = Pointer[Float32, ImmAnyOrigin](unsafe_from_address=Int(g0))
            var b0_ro = Pointer[Float32, ImmAnyOrigin](unsafe_from_address=Int(b0))
            var r1_ro = Pointer[Float32, ImmAnyOrigin](unsafe_from_address=Int(r1))
            var g1_ro = Pointer[Float32, ImmAnyOrigin](unsafe_from_address=Int(g1))
            var b1_ro = Pointer[Float32, ImmAnyOrigin](unsafe_from_address=Int(b1))

            if c.dst_pix_fmt == PIX_YUV420P:
                store_rgb_pair_to_yuv420p(
                    r0_ro, g0_ro, b0_ro, r1_ro, g1_ro, b1_ro,
                    dst_p0.unsafe_offset(row0 * c.dst_s0),
                    dst_p0.unsafe_offset(row1 * c.dst_s0),
                    dst_p1.unsafe_offset(pair * c.dst_s1),
                    dst_p2.unsafe_offset(pair * c.dst_s1),
                    dst_w, c.dc,
                )
            else:
                var ch = 4 if c.dst_pix_fmt == PIX_RGBA else 3
                store_rgb_row_packed(r0_ro, g0_ro, b0_ro, dst_p0.unsafe_offset(row0 * c.dst_s0), dst_w, ch)
                store_rgb_row_packed(r1_ro, g1_ro, b1_ro, dst_p0.unsafe_offset(row1 * c.dst_s0), dst_w, ch)
        return

    # Scaled path: persistent per-worker sliding-window ring buffer (zero malloc, tags persist across strips!)
    var h_starts = Pointer[Int32, ImmAnyOrigin](unsafe_from_address=c.h_starts)
    var h_counts = Pointer[Int32, ImmAnyOrigin](unsafe_from_address=c.h_counts)
    var h_weights = Pointer[Float32, ImmAnyOrigin](unsafe_from_address=c.h_weights)
    var h_blk_starts = Pointer[Int32, ImmAnyOrigin](unsafe_from_address=c.h_blk_starts)
    var h_blk_spans = Pointer[Int32, ImmAnyOrigin](unsafe_from_address=c.h_blk_spans)
    var h_blk_offsets = Pointer[Int32, ImmAnyOrigin](unsafe_from_address=c.h_blk_offsets)
    var h_blk_weights = Pointer[Float32, ImmAnyOrigin](unsafe_from_address=c.h_blk_weights)
    var v_starts = Pointer[Int32, ImmAnyOrigin](unsafe_from_address=c.v_starts)
    var v_counts = Pointer[Int32, ImmAnyOrigin](unsafe_from_address=c.v_counts)
    var v_weights = Pointer[Float32, ImmAnyOrigin](unsafe_from_address=c.v_weights)

    var ring_row_f32s = dst_f32_stride * 3
    var u_up = Pointer[UInt8, MutUntrackedOrigin](unsafe_from_address=mem)
    var v_up = Pointer[UInt8, MutUntrackedOrigin](unsafe_from_address=mem + uv_row_bytes)
    var cur = mem + uv_row_bytes * 2
    var tmp_r = Pointer[Float32, MutUntrackedOrigin](unsafe_from_address=cur)
    var tmp_g = Pointer[Float32, MutUntrackedOrigin](unsafe_from_address=cur + src_f32_stride * 4)
    var tmp_b = Pointer[Float32, MutUntrackedOrigin](unsafe_from_address=cur + src_f32_stride * 8)
    cur += src_f32_stride * 12

    var out_r0 = Pointer[Float32, MutUntrackedOrigin](unsafe_from_address=cur)
    var out_g0 = Pointer[Float32, MutUntrackedOrigin](unsafe_from_address=cur + dst_f32_stride * 4)
    var out_b0 = Pointer[Float32, MutUntrackedOrigin](unsafe_from_address=cur + dst_f32_stride * 8)
    var out_r1 = Pointer[Float32, MutUntrackedOrigin](unsafe_from_address=cur + dst_f32_stride * 12)
    var out_g1 = Pointer[Float32, MutUntrackedOrigin](unsafe_from_address=cur + dst_f32_stride * 16)
    var out_b1 = Pointer[Float32, MutUntrackedOrigin](unsafe_from_address=cur + dst_f32_stride * 20)
    var ring_base = cur + dst_f32_stride * 24

    var tags = Pointer[Int64, MutUntrackedOrigin](
        unsafe_from_address=c.ring_tags_base + wid * RING_SLOTS * 8
    )

    for pair in range(Int(start_pair), Int(end_pair)):
        for sub in range(2):
            var dy = pair * 2 + sub
            var sy0 = Int(v_starts[unsafe_offset=dy])
            var vcnt = Int(v_counts[unsafe_offset=dy])
            var vwb = dy * c.v_max_taps

            for k in range(vcnt):
                var sy = sy0 + k
                var slot = sy & (RING_SLOTS - 1)
                var wanted_tag = c.frame_gen_key | Int64(sy)
                if tags[unsafe_offset=slot] != wanted_tag:
                    var cy = sy >> 1
                    var nbr_cy = cy - 1 if (sy & 1) == 0 else cy + 1
                    if nbr_cy < 0:
                        nbr_cy = 0
                    if nbr_cy >= src_uv_h:
                        nbr_cy = src_uv_h - 1

                    decode_grade_row_f32(
                        src_y_base.unsafe_offset(sy * c.src_y_stride),
                        src_u_base.unsafe_offset(cy * c.src_uv_stride),
                        src_u_base.unsafe_offset(nbr_cy * c.src_uv_stride),
                        src_v_base.unsafe_offset(cy * c.src_uv_stride),
                        src_v_base.unsafe_offset(nbr_cy * c.src_uv_stride),
                        u_up, v_up, tmp_r, tmp_g, tmp_b, src_w, c.sc, c.affine, c.gamma_active, c.gamma_val, c.clamp_min, c.clamp_max,
                    )

                    var slot_addr = ring_base + slot * ring_row_f32s * 4
                    if c.h_has_blocks:
                        h_resample_row_f32_blocked(
                            Pointer[Float32, ImmAnyOrigin](unsafe_from_address=Int(tmp_r)),
                            Pointer[Float32, ImmAnyOrigin](unsafe_from_address=Int(tmp_g)),
                            Pointer[Float32, ImmAnyOrigin](unsafe_from_address=Int(tmp_b)),
                            Pointer[Float32, MutUntrackedOrigin](unsafe_from_address=slot_addr),
                            Pointer[Float32, MutUntrackedOrigin](unsafe_from_address=slot_addr + dst_f32_stride * 4),
                            Pointer[Float32, MutUntrackedOrigin](unsafe_from_address=slot_addr + dst_f32_stride * 8),
                            dst_w, c.h_num_blocks, h_blk_starts, h_blk_spans, h_blk_offsets, h_blk_weights,
                            c.h_max_taps, h_starts, h_counts, h_weights,
                        )
                    else:
                        h_resample_row_f32(
                            Pointer[Float32, ImmAnyOrigin](unsafe_from_address=Int(tmp_r)),
                            Pointer[Float32, ImmAnyOrigin](unsafe_from_address=Int(tmp_g)),
                            Pointer[Float32, ImmAnyOrigin](unsafe_from_address=Int(tmp_b)),
                            Pointer[Float32, MutUntrackedOrigin](unsafe_from_address=slot_addr),
                            Pointer[Float32, MutUntrackedOrigin](unsafe_from_address=slot_addr + dst_f32_stride * 4),
                            Pointer[Float32, MutUntrackedOrigin](unsafe_from_address=slot_addr + dst_f32_stride * 8),
                            dst_w, c.h_max_taps, h_starts, h_counts, h_weights,
                        )
                    tags[unsafe_offset=slot] = wanted_tag

            var dr = out_r0 if sub == 0 else out_r1
            var dg = out_g0 if sub == 0 else out_g1
            var db = out_b0 if sub == 0 else out_b1

            var x = 0
            while x + 16 <= dst_w:
                var ar0 = SIMD[DType.float32, 8](0.0)
                var ag0 = SIMD[DType.float32, 8](0.0)
                var ab0 = SIMD[DType.float32, 8](0.0)
                var ar1 = SIMD[DType.float32, 8](0.0)
                var ag1 = SIMD[DType.float32, 8](0.0)
                var ab1 = SIMD[DType.float32, 8](0.0)
                for k in range(vcnt):
                    var slot = (sy0 + k) & (RING_SLOTS - 1)
                    var wv = SIMD[DType.float32, 8](v_weights[unsafe_offset=vwb + k])
                    var slot_addr = ring_base + slot * ring_row_f32s * 4
                    var pr = Pointer[Float32, ImmAnyOrigin](unsafe_from_address=slot_addr)
                    var pg = Pointer[Float32, ImmAnyOrigin](unsafe_from_address=slot_addr + dst_f32_stride * 4)
                    var pb = Pointer[Float32, ImmAnyOrigin](unsafe_from_address=slot_addr + dst_f32_stride * 8)
                    ar0 = pr.unsafe_offset(x).unsafe_load[width=8]().fma(wv, ar0)
                    ag0 = pg.unsafe_offset(x).unsafe_load[width=8]().fma(wv, ag0)
                    ab0 = pb.unsafe_offset(x).unsafe_load[width=8]().fma(wv, ab0)
                    ar1 = pr.unsafe_offset(x + 8).unsafe_load[width=8]().fma(wv, ar1)
                    ag1 = pg.unsafe_offset(x + 8).unsafe_load[width=8]().fma(wv, ag1)
                    ab1 = pb.unsafe_offset(x + 8).unsafe_load[width=8]().fma(wv, ab1)
                dr.unsafe_offset(x).unsafe_store(ar0)
                dg.unsafe_offset(x).unsafe_store(ag0)
                db.unsafe_offset(x).unsafe_store(ab0)
                dr.unsafe_offset(x + 8).unsafe_store(ar1)
                dg.unsafe_offset(x + 8).unsafe_store(ag1)
                db.unsafe_offset(x + 8).unsafe_store(ab1)
                x += 16

            while x + 8 <= dst_w:
                var ar = SIMD[DType.float32, 8](0.0)
                var ag = SIMD[DType.float32, 8](0.0)
                var ab = SIMD[DType.float32, 8](0.0)
                for k in range(vcnt):
                    var slot = (sy0 + k) & (RING_SLOTS - 1)
                    var wv = SIMD[DType.float32, 8](v_weights[unsafe_offset=vwb + k])
                    var slot_addr = ring_base + slot * ring_row_f32s * 4
                    ar = Pointer[Float32, ImmAnyOrigin](unsafe_from_address=slot_addr).unsafe_offset(x).unsafe_load[width=8]().fma(wv, ar)
                    ag = Pointer[Float32, ImmAnyOrigin](unsafe_from_address=slot_addr + dst_f32_stride * 4).unsafe_offset(x).unsafe_load[width=8]().fma(wv, ag)
                    ab = Pointer[Float32, ImmAnyOrigin](unsafe_from_address=slot_addr + dst_f32_stride * 8).unsafe_offset(x).unsafe_load[width=8]().fma(wv, ab)
                dr.unsafe_offset(x).unsafe_store(ar)
                dg.unsafe_offset(x).unsafe_store(ag)
                db.unsafe_offset(x).unsafe_store(ab)
                x += 8

            while x < dst_w:
                var ar: Float32 = 0.0
                var ag: Float32 = 0.0
                var ab: Float32 = 0.0
                for k in range(vcnt):
                    var slot = (sy0 + k) & (RING_SLOTS - 1)
                    var wv = v_weights[unsafe_offset=vwb + k]
                    var slot_addr = ring_base + slot * ring_row_f32s * 4
                    ar = Pointer[Float32, ImmAnyOrigin](unsafe_from_address=slot_addr)[unsafe_offset=x].fma(wv, ar)
                    ag = Pointer[Float32, ImmAnyOrigin](unsafe_from_address=slot_addr + dst_f32_stride * 4)[unsafe_offset=x].fma(wv, ag)
                    ab = Pointer[Float32, ImmAnyOrigin](unsafe_from_address=slot_addr + dst_f32_stride * 8)[unsafe_offset=x].fma(wv, ab)
                dr[unsafe_offset=x] = ar
                dg[unsafe_offset=x] = ag
                db[unsafe_offset=x] = ab
                x += 1

        var r0_ro = Pointer[Float32, ImmAnyOrigin](unsafe_from_address=Int(out_r0))
        var g0_ro = Pointer[Float32, ImmAnyOrigin](unsafe_from_address=Int(out_g0))
        var b0_ro = Pointer[Float32, ImmAnyOrigin](unsafe_from_address=Int(out_b0))
        var r1_ro = Pointer[Float32, ImmAnyOrigin](unsafe_from_address=Int(out_r1))
        var g1_ro = Pointer[Float32, ImmAnyOrigin](unsafe_from_address=Int(out_g1))
        var b1_ro = Pointer[Float32, ImmAnyOrigin](unsafe_from_address=Int(out_b1))

        if c.dst_pix_fmt == PIX_YUV420P:
            store_rgb_pair_to_yuv420p(
                r0_ro, g0_ro, b0_ro, r1_ro, g1_ro, b1_ro,
                dst_p0.unsafe_offset((pair * 2) * c.dst_s0),
                dst_p0.unsafe_offset((pair * 2 + 1) * c.dst_s0),
                dst_p1.unsafe_offset(pair * c.dst_s1),
                dst_p2.unsafe_offset(pair * c.dst_s1),
                dst_w, c.dc,
            )
        else:
            var ch = 4 if c.dst_pix_fmt == PIX_RGBA else 3
            store_rgb_row_packed(r0_ro, g0_ro, b0_ro, dst_p0.unsafe_offset((pair * 2) * c.dst_s0), dst_w, ch)
            store_rgb_row_packed(r1_ro, g1_ro, b1_ro, dst_p0.unsafe_offset((pair * 2 + 1) * c.dst_s0), dst_w, ch)


def execute_fused_yuv420_pipeline(
    src_y_addr: Int,
    src_y_stride: Int,
    src_u_addr: Int,
    src_v_addr: Int,
    src_uv_stride: Int,
    ref dst: VideoFrame,
    mut plan: FusedVideoPlan,
    threads: Int = 0,
) raises:
    """Executes the compiled single-pass fused video pipeline with zero per-frame allocations."""
    if dst.width != plan.dst_w or dst.height != plan.dst_h:
        raise Error("Destination VideoFrame dimensions do not match FusedVideoPlan")
    if dst.format.pixel_format != plan.dst_pix_fmt:
        raise Error("Destination pixel format does not match FusedVideoPlan")

    plan.frame_gen += 1
    var gen_key = plan.frame_gen << 20

    var cy_off = plan.crop_y >> 1
    var cx_off = plan.crop_x >> 1
    var ctx = _FusedCtx(
        src_y_addr + plan.crop_y * src_y_stride + plan.crop_x,
        src_u_addr + cy_off * src_uv_stride + cx_off,
        src_v_addr + cy_off * src_uv_stride + cx_off,
        src_y_stride,
        src_uv_stride,
        plan.crop_w,
        plan.crop_h,
        dst.plane_addr(0),
        dst.plane_addr(1) if plan.dst_pix_fmt == PIX_YUV420P else 0,
        dst.plane_addr(2) if plan.dst_pix_fmt == PIX_YUV420P else 0,
        dst.p0.stride,
        dst.p1.stride if plan.dst_pix_fmt == PIX_YUV420P else 0,
        plan.dst_w,
        plan.dst_h,
        plan.dst_pix_fmt,
        plan.do_scale,
        ColorCoeffs.for_spec(plan.src_matrix, plan.src_range),
        ColorCoeffs.for_spec(plan.dst_matrix, plan.dst_range),
        plan.affine,
        plan.gamma_lut.active,
        plan.gamma_lut.gamma,
        plan.gamma_lut.clamp_min,
        plan.gamma_lut.clamp_max,
        plan.h_plan.max_taps,
        Int(plan.h_plan.starts.unsafe_ptr()) if plan.do_scale else 0,
        Int(plan.h_plan.counts.unsafe_ptr()) if plan.do_scale else 0,
        Int(plan.h_plan.weights.unsafe_ptr()) if plan.do_scale else 0,
        plan.h_plan.has_blocks if plan.do_scale else False,
        plan.h_plan.num_blocks if plan.do_scale else 0,
        Int(plan.h_plan.blk_starts.unsafe_ptr()) if (plan.do_scale and plan.h_plan.has_blocks) else 0,
        Int(plan.h_plan.blk_spans.unsafe_ptr()) if (plan.do_scale and plan.h_plan.has_blocks) else 0,
        Int(plan.h_plan.blk_offsets.unsafe_ptr()) if (plan.do_scale and plan.h_plan.has_blocks) else 0,
        Int(plan.h_plan.blk_weights.unsafe_ptr()) if (plan.do_scale and plan.h_plan.has_blocks) else 0,
        plan.v_plan.max_taps,
        Int(plan.v_plan.starts.unsafe_ptr()) if plan.do_scale else 0,
        Int(plan.v_plan.counts.unsafe_ptr()) if plan.do_scale else 0,
        Int(plan.v_plan.weights.unsafe_ptr()) if plan.do_scale else 0,
        plan.worker_scratch.data_addr(),
        plan.worker_stride_bytes,
        plan.ring_tags.data_addr(),
        gen_key,
    )

    pal_pool_dispatch(
        _fused_worker,
        Int(Pointer(to=ctx)),
        plan.dst_h >> 1,
        16,
        threads,
    )
    keep(ctx)
