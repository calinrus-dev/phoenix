"""SIMD chroma upsampling, row decoding/grading, horizontal resampling, and YUV/RGB row packing."""

from std.math import floor
from std.memory import bitcast
from .color_math import AffineRgb3x4, ColorCoeffs


@always_inline
def _pow_gamma_simd[W: Int](
    x: SIMD[DType.float32, W], gamma: Float32
) -> SIMD[DType.float32, W]:
    """Pure AVX2 FMA degree-4 Chebyshev x^gamma (max err < 0.03 LSB, 0 memory loads)."""
    var safe_x = x.clamp(Float32(1e-6), Float32(1.0))
    var xi = bitcast[DType.int32, W](safe_x)
    var e = ((xi >> 23) - 127).cast[DType.float32]()
    var m = bitcast[DType.float32, W]((xi & 0x007FFFFF) | 0x3F800000)

    # Degree-4 Chebyshev minimax log2(m) on [1, 2] (max error 1.15e-4)
    var log2_m = m.fma(Float32(-0.07844068), Float32(0.62603218))
    log2_m = m.fma(log2_m, Float32(-2.07833517))
    log2_m = m.fma(log2_m, Float32(4.02921139))
    log2_m = m.fma(log2_m, Float32(-2.49835315))

    var y = (e + log2_m) * gamma
    var yi = floor(y)
    var f = y - yi

    # Degree-4 Chebyshev minimax 2^f on [0, 1] (max error 3.92e-6)
    var p = f.fma(Float32(0.01367031), Float32(0.05174500))
    p = f.fma(p, Float32(0.24160436))
    p = f.fma(p, Float32(0.69297292))
    p = f.fma(p, Float32(1.00000349))

    var exp_bits = (yi.cast[DType.int32]() + 127) << 23
    var res = p * bitcast[DType.float32, W](exp_bits)
    return x.gt(Float32(1e-6)).select(res.clamp(Float32(0.0), Float32(1.0)), SIMD[DType.float32, W](0.0))


@always_inline
def upsample_chroma_row_mpeg2(
    c_cur: Pointer[UInt8, ImmutAnyOrigin],
    c_nbr: Pointer[UInt8, ImmutAnyOrigin],
    uv_w: Int,
    out_row: Pointer[UInt8, MutUntrackedOrigin],
    width: Int,
):
    """Upsamples one luma row's chroma using 3/4 cur + 1/4 neighbor and horizontal Left siting."""
    var cx = 0
    while cx + 16 <= uv_w - 1:
        var vc0 = c_cur.unsafe_offset(cx).unsafe_load[width=16]().cast[DType.uint16]()
        var vc1 = c_cur.unsafe_offset(cx + 1).unsafe_load[width=16]().cast[DType.uint16]()
        var vn0 = c_nbr.unsafe_offset(cx).unsafe_load[width=16]().cast[DType.uint16]()
        var vn1 = c_nbr.unsafe_offset(cx + 1).unsafe_load[width=16]().cast[DType.uint16]()

        var v_even = (vc0 * 3 + vn0 + 2) >> 2
        var v_next = (vc1 * 3 + vn1 + 2) >> 2
        var v_odd = (v_even + v_next + 1) >> 1
        var packed = v_even.cast[DType.uint8]().interleave(v_odd.cast[DType.uint8]())
        out_row.unsafe_offset(cx * 2).unsafe_store(packed)
        cx += 16

    while cx < uv_w:
        var cx1 = cx + 1 if cx + 1 < uv_w else uv_w - 1
        var e0 = (Int(c_cur[unsafe_offset=cx]) * 3 + Int(c_nbr[unsafe_offset=cx]) + 2) >> 2
        var e1 = (Int(c_cur[unsafe_offset=cx1]) * 3 + Int(c_nbr[unsafe_offset=cx1]) + 2) >> 2
        var x = cx * 2
        out_row[unsafe_offset=x] = UInt8(e0)
        if x + 1 < width:
            out_row[unsafe_offset=x + 1] = UInt8((e0 + e1 + 1) >> 1)
        cx += 1


@always_inline
def decode_grade_row_f32(
    y_row: Pointer[UInt8, ImmutAnyOrigin],
    u_cur: Pointer[UInt8, ImmutAnyOrigin],
    u_nbr: Pointer[UInt8, ImmutAnyOrigin],
    v_cur: Pointer[UInt8, ImmutAnyOrigin],
    v_nbr: Pointer[UInt8, ImmutAnyOrigin],
    u_up: Pointer[UInt8, MutUntrackedOrigin],
    v_up: Pointer[UInt8, MutUntrackedOrigin],
    r_out: Pointer[Float32, MutUntrackedOrigin],
    g_out: Pointer[Float32, MutUntrackedOrigin],
    b_out: Pointer[Float32, MutUntrackedOrigin],
    width: Int,
    sc: ColorCoeffs,
    affine: AffineRgb3x4,
    gamma_active: Bool,
    gamma_val: Float32,
    clamp_min: Float32,
    clamp_max: Float32,
):
    """Decodes 1 YUV420p row -> MPEG-2 bilinear chroma -> RGB [0,1] -> affine -> SIMD gamma."""
    var uv_w = width >> 1
    upsample_chroma_row_mpeg2(u_cur, u_nbr, uv_w, u_up, width)
    upsample_chroma_row_mpeg2(v_cur, v_nbr, uv_w, v_up, width)

    var u_ro = Pointer[UInt8, ImmutAnyOrigin](unsafe_from_address=Int(u_up))
    var v_ro = Pointer[UInt8, ImmutAnyOrigin](unsafe_from_address=Int(v_up))

    comptime INV255 = Float32(1.0 / 255.0)
    var ys = sc.y_scale * INV255
    var rv = sc.r_v * INV255
    var gu = sc.g_u * INV255
    var gv = sc.g_v * INV255
    var bu = sc.b_u * INV255

    var x = 0
    if gamma_active:
        while x + 8 <= width:
            var yy = (
                y_row.unsafe_offset(x).unsafe_load[width=8]().cast[DType.float32]() - sc.y_off
            ) * ys
            var uu = u_ro.unsafe_offset(x).unsafe_load[width=8]().cast[DType.float32]() - 128.0
            var vv = v_ro.unsafe_offset(x).unsafe_load[width=8]().cast[DType.float32]() - 128.0

            var r = vv.fma(rv, yy).clamp(0.0, 1.0)
            var g = vv.fma(gv, uu.fma(gu, yy)).clamp(0.0, 1.0)
            var b = uu.fma(bu, yy).clamp(0.0, 1.0)

            var graded = affine.apply_simd[8](r, g, b)
            var gr = graded[0].clamp(clamp_min, clamp_max)
            var gg = graded[1].clamp(clamp_min, clamp_max)
            var gb = graded[2].clamp(clamp_min, clamp_max)

            r_out.unsafe_offset(x).unsafe_store(_pow_gamma_simd[8](gr, gamma_val))
            g_out.unsafe_offset(x).unsafe_store(_pow_gamma_simd[8](gg, gamma_val))
            b_out.unsafe_offset(x).unsafe_store(_pow_gamma_simd[8](gb, gamma_val))
            x += 8
    else:
        while x + 8 <= width:
            var yy = (
                y_row.unsafe_offset(x).unsafe_load[width=8]().cast[DType.float32]() - sc.y_off
            ) * ys
            var uu = u_ro.unsafe_offset(x).unsafe_load[width=8]().cast[DType.float32]() - 128.0
            var vv = v_ro.unsafe_offset(x).unsafe_load[width=8]().cast[DType.float32]() - 128.0

            var r = vv.fma(rv, yy).clamp(0.0, 1.0)
            var g = vv.fma(gv, uu.fma(gu, yy)).clamp(0.0, 1.0)
            var b = uu.fma(bu, yy).clamp(0.0, 1.0)

            var graded = affine.apply_simd[8](r, g, b)
            r_out.unsafe_offset(x).unsafe_store(graded[0].clamp(clamp_min, clamp_max))
            g_out.unsafe_offset(x).unsafe_store(graded[1].clamp(clamp_min, clamp_max))
            b_out.unsafe_offset(x).unsafe_store(graded[2].clamp(clamp_min, clamp_max))
            x += 8

    while x < width:
        var yy = (Float32(y_row[unsafe_offset=x]) - sc.y_off) * ys
        var uu = Float32(u_ro[unsafe_offset=x]) - 128.0
        var vv = Float32(v_ro[unsafe_offset=x]) - 128.0
        var r = (yy + vv * rv).clamp(0.0, 1.0)
        var g = (yy + uu * gu + vv * gv).clamp(0.0, 1.0)
        var b = (yy + uu * bu).clamp(0.0, 1.0)
        var graded = affine.apply_simd[1](r, g, b)
        var gr = graded[0][0].clamp(clamp_min, clamp_max)
        var gg = graded[1][0].clamp(clamp_min, clamp_max)
        var gb = graded[2][0].clamp(clamp_min, clamp_max)
        if gamma_active:
            gr = _pow_gamma_simd[1](gr, gamma_val)[0]
            gg = _pow_gamma_simd[1](gg, gamma_val)[0]
            gb = _pow_gamma_simd[1](gb, gamma_val)[0]
        r_out[unsafe_offset=x] = gr
        g_out[unsafe_offset=x] = gg
        b_out[unsafe_offset=x] = gb
        x += 1


@always_inline
def h_resample_row_f32_blocked(
    src_r: Pointer[Float32, ImmutAnyOrigin],
    src_g: Pointer[Float32, ImmutAnyOrigin],
    src_b: Pointer[Float32, ImmutAnyOrigin],
    dst_r: Pointer[Float32, MutUntrackedOrigin],
    dst_g: Pointer[Float32, MutUntrackedOrigin],
    dst_b: Pointer[Float32, MutUntrackedOrigin],
    dst_w: Int,
    num_blocks: Int,
    blk_starts: Pointer[Int32, ImmutAnyOrigin],
    blk_spans: Pointer[Int32, ImmutAnyOrigin],
    blk_offsets: Pointer[Int32, ImmutAnyOrigin],
    blk_weights: Pointer[Float32, ImmutAnyOrigin],
    max_taps: Int,
    starts: Pointer[Int32, ImmutAnyOrigin],
    counts: Pointer[Int32, ImmutAnyOrigin],
    weights: Pointer[Float32, ImmutAnyOrigin],
):
    """Zero-shuffle AVX2 horizontal FIR computing 8 RGB output pixels simultaneously."""
    for b in range(num_blocks):
        var s0 = Int(blk_starts[unsafe_offset=b])
        var span = Int(blk_spans[unsafe_offset=b])
        var wbase = Int(blk_offsets[unsafe_offset=b])
        var ar = SIMD[DType.float32, 8](0.0)
        var ag = SIMD[DType.float32, 8](0.0)
        var ab = SIMD[DType.float32, 8](0.0)
        var t = 0
        while t + 2 <= span:
            var w0 = blk_weights.unsafe_offset(wbase + t * 8).unsafe_load[width=8]()
            var w1 = blk_weights.unsafe_offset(wbase + (t + 1) * 8).unsafe_load[width=8]()
            ar = w0.fma(SIMD[DType.float32, 8](src_r[unsafe_offset=s0 + t]), ar)
            ag = w0.fma(SIMD[DType.float32, 8](src_g[unsafe_offset=s0 + t]), ag)
            ab = w0.fma(SIMD[DType.float32, 8](src_b[unsafe_offset=s0 + t]), ab)
            ar = w1.fma(SIMD[DType.float32, 8](src_r[unsafe_offset=s0 + t + 1]), ar)
            ag = w1.fma(SIMD[DType.float32, 8](src_g[unsafe_offset=s0 + t + 1]), ag)
            ab = w1.fma(SIMD[DType.float32, 8](src_b[unsafe_offset=s0 + t + 1]), ab)
            t += 2
        if t < span:
            var w0 = blk_weights.unsafe_offset(wbase + t * 8).unsafe_load[width=8]()
            ar = w0.fma(SIMD[DType.float32, 8](src_r[unsafe_offset=s0 + t]), ar)
            ag = w0.fma(SIMD[DType.float32, 8](src_g[unsafe_offset=s0 + t]), ag)
            ab = w0.fma(SIMD[DType.float32, 8](src_b[unsafe_offset=s0 + t]), ab)
        var dx = b * 8
        dst_r.unsafe_offset(dx).unsafe_store(ar)
        dst_g.unsafe_offset(dx).unsafe_store(ag)
        dst_b.unsafe_offset(dx).unsafe_store(ab)

    # Tail pixels if dst_w is not divisible by 8.
    var tail_start = num_blocks * 8
    _ = counts
    for dx in range(tail_start, dst_w):
        var s0 = Int(starts[unsafe_offset=dx])
        var wb = dx * max_taps
        var ar = SIMD[DType.float32, 4](0.0)
        var ag = SIMD[DType.float32, 4](0.0)
        var ab = SIMD[DType.float32, 4](0.0)
        var k = 0
        while k < max_taps:
            var w = weights.unsafe_offset(wb + k).unsafe_load[width=4]()
            ar = src_r.unsafe_offset(s0 + k).unsafe_load[width=4]().fma(w, ar)
            ag = src_g.unsafe_offset(s0 + k).unsafe_load[width=4]().fma(w, ag)
            ab = src_b.unsafe_offset(s0 + k).unsafe_load[width=4]().fma(w, ab)
            k += 4
        dst_r[unsafe_offset=dx] = ar.reduce_add()
        dst_g[unsafe_offset=dx] = ag.reduce_add()
        dst_b[unsafe_offset=dx] = ab.reduce_add()


@always_inline
def h_resample_row_f32(
    src_r: Pointer[Float32, ImmutAnyOrigin],
    src_g: Pointer[Float32, ImmutAnyOrigin],
    src_b: Pointer[Float32, ImmutAnyOrigin],
    dst_r: Pointer[Float32, MutUntrackedOrigin],
    dst_g: Pointer[Float32, MutUntrackedOrigin],
    dst_b: Pointer[Float32, MutUntrackedOrigin],
    dst_w: Int,
    max_taps: Int,
    starts: Pointer[Int32, ImmutAnyOrigin],
    counts: Pointer[Int32, ImmutAnyOrigin],
    weights: Pointer[Float32, ImmutAnyOrigin],
):
    """AVX2 8-wide SIMD horizontal separable FIR resampler over zero-padded weights."""
    _ = counts
    if max_taps == 4:
        for dx in range(dst_w):
            var s0 = Int(starts[unsafe_offset=dx])
            var w = weights.unsafe_offset(dx * 4).unsafe_load[width=4]()
            dst_r[unsafe_offset=dx] = (src_r.unsafe_offset(s0).unsafe_load[width=4]() * w).reduce_add()
            dst_g[unsafe_offset=dx] = (src_g.unsafe_offset(s0).unsafe_load[width=4]() * w).reduce_add()
            dst_b[unsafe_offset=dx] = (src_b.unsafe_offset(s0).unsafe_load[width=4]() * w).reduce_add()
        return

    if max_taps == 8:
        for dx in range(dst_w):
            var s0 = Int(starts[unsafe_offset=dx])
            var w = weights.unsafe_offset(dx * 8).unsafe_load[width=8]()
            dst_r[unsafe_offset=dx] = (src_r.unsafe_offset(s0).unsafe_load[width=8]() * w).reduce_add()
            dst_g[unsafe_offset=dx] = (src_g.unsafe_offset(s0).unsafe_load[width=8]() * w).reduce_add()
            dst_b[unsafe_offset=dx] = (src_b.unsafe_offset(s0).unsafe_load[width=8]() * w).reduce_add()
        return

    if max_taps == 12:
        for dx in range(dst_w):
            var s0 = Int(starts[unsafe_offset=dx])
            var wb = dx * 12
            var w0 = weights.unsafe_offset(wb).unsafe_load[width=8]()
            var w1 = weights.unsafe_offset(wb + 8).unsafe_load[width=4]()
            dst_r[unsafe_offset=dx] = (
                (src_r.unsafe_offset(s0).unsafe_load[width=8]() * w0).reduce_add()
                + (src_r.unsafe_offset(s0 + 8).unsafe_load[width=4]() * w1).reduce_add()
            )
            dst_g[unsafe_offset=dx] = (
                (src_g.unsafe_offset(s0).unsafe_load[width=8]() * w0).reduce_add()
                + (src_g.unsafe_offset(s0 + 8).unsafe_load[width=4]() * w1).reduce_add()
            )
            dst_b[unsafe_offset=dx] = (
                (src_b.unsafe_offset(s0).unsafe_load[width=8]() * w0).reduce_add()
                + (src_b.unsafe_offset(s0 + 8).unsafe_load[width=4]() * w1).reduce_add()
            )
        return

    if max_taps == 16:
        for dx in range(dst_w):
            var s0 = Int(starts[unsafe_offset=dx])
            var wb = dx * 16
            var w0 = weights.unsafe_offset(wb).unsafe_load[width=8]()
            var w1 = weights.unsafe_offset(wb + 8).unsafe_load[width=8]()
            var ar = src_r.unsafe_offset(s0 + 8).unsafe_load[width=8]().fma(
                w1, src_r.unsafe_offset(s0).unsafe_load[width=8]() * w0
            )
            var ag = src_g.unsafe_offset(s0 + 8).unsafe_load[width=8]().fma(
                w1, src_g.unsafe_offset(s0).unsafe_load[width=8]() * w0
            )
            var ab = src_b.unsafe_offset(s0 + 8).unsafe_load[width=8]().fma(
                w1, src_b.unsafe_offset(s0).unsafe_load[width=8]() * w0
            )
            dst_r[unsafe_offset=dx] = ar.reduce_add()
            dst_g[unsafe_offset=dx] = ag.reduce_add()
            dst_b[unsafe_offset=dx] = ab.reduce_add()
        return

    for dx in range(dst_w):
        var s0 = Int(starts[unsafe_offset=dx])
        var wb = dx * max_taps
        var ar = SIMD[DType.float32, 4](0.0)
        var ag = SIMD[DType.float32, 4](0.0)
        var ab = SIMD[DType.float32, 4](0.0)
        var k = 0
        while k < max_taps:
            var w = weights.unsafe_offset(wb + k).unsafe_load[width=4]()
            ar = src_r.unsafe_offset(s0 + k).unsafe_load[width=4]().fma(w, ar)
            ag = src_g.unsafe_offset(s0 + k).unsafe_load[width=4]().fma(w, ag)
            ab = src_b.unsafe_offset(s0 + k).unsafe_load[width=4]().fma(w, ab)
            k += 4
        dst_r[unsafe_offset=dx] = ar.reduce_add()
        dst_g[unsafe_offset=dx] = ag.reduce_add()
        dst_b[unsafe_offset=dx] = ab.reduce_add()


@always_inline
def store_rgb_pair_to_yuv420p(
    r0: Pointer[Float32, ImmutAnyOrigin],
    g0: Pointer[Float32, ImmutAnyOrigin],
    b0: Pointer[Float32, ImmutAnyOrigin],
    r1: Pointer[Float32, ImmutAnyOrigin],
    g1: Pointer[Float32, ImmutAnyOrigin],
    b1: Pointer[Float32, ImmutAnyOrigin],
    y0_out: Pointer[UInt8, MutUntrackedOrigin],
    y1_out: Pointer[UInt8, MutUntrackedOrigin],
    u_out: Pointer[UInt8, MutUntrackedOrigin],
    v_out: Pointer[UInt8, MutUntrackedOrigin],
    dst_w: Int,
    dc: ColorCoeffs,
):
    """Fused SIMD Float32 RGB [0, 1] pair -> 2 Y rows + 1 2x2-averaged U/V chroma row."""
    var yr = dc.y_r * 255.0
    var yg = dc.y_g * 255.0
    var yb = dc.y_b * 255.0
    var y_off = dc.y_off + 0.5
    var ur = dc.u_r * 255.0
    var ug = dc.u_g * 255.0
    var ub = dc.u_b * 255.0
    var vr = dc.v_r * 255.0
    var vg = dc.v_g * 255.0
    var vb = dc.v_b * 255.0

    var x = 0
    while x + 8 <= dst_w:
        var rv0 = r0.unsafe_offset(x).unsafe_load[width=8]().clamp(0.0, 1.0)
        var gv0 = g0.unsafe_offset(x).unsafe_load[width=8]().clamp(0.0, 1.0)
        var bv0 = b0.unsafe_offset(x).unsafe_load[width=8]().clamp(0.0, 1.0)

        var rv1 = r1.unsafe_offset(x).unsafe_load[width=8]().clamp(0.0, 1.0)
        var gv1 = g1.unsafe_offset(x).unsafe_load[width=8]().clamp(0.0, 1.0)
        var bv1 = b1.unsafe_offset(x).unsafe_load[width=8]().clamp(0.0, 1.0)

        var yv0 = bv0.fma(yb, gv0.fma(yg, rv0.fma(yr, y_off))).clamp(0.0, 255.0).cast[DType.uint8]()
        var yv1 = bv1.fma(yb, gv1.fma(yg, rv1.fma(yr, y_off))).clamp(0.0, 255.0).cast[DType.uint8]()
        y0_out.unsafe_offset(x).unsafe_store(yv0)
        y1_out.unsafe_offset(x).unsafe_store(yv1)

        var rm = (rv0 + rv1) * 0.5
        var gm = (gv0 + gv1) * 0.5
        var bm = (bv0 + bv1) * 0.5

        var r_pair = rm.deinterleave()
        var g_pair = gm.deinterleave()
        var b_pair = bm.deinterleave()

        var ra = (r_pair[0] + r_pair[1]) * 0.5
        var ga = (g_pair[0] + g_pair[1]) * 0.5
        var ba = (b_pair[0] + b_pair[1]) * 0.5

        var uv = ba.fma(ub, ga.fma(ug, ra.fma(ur, Float32(128.5)))).clamp(0.0, 255.0).cast[DType.uint8]()
        var vv = ba.fma(vb, ga.fma(vg, ra.fma(vr, Float32(128.5)))).clamp(0.0, 255.0).cast[DType.uint8]()
        u_out.unsafe_offset(x >> 1).unsafe_store(uv)
        v_out.unsafe_offset(x >> 1).unsafe_store(vv)
        x += 8

    while x + 2 <= dst_w:
        for k in range(2):
            var cr0 = r0[unsafe_offset=x + k].clamp(0.0, 1.0)
            var cg0 = g0[unsafe_offset=x + k].clamp(0.0, 1.0)
            var cb0 = b0[unsafe_offset=x + k].clamp(0.0, 1.0)
            y0_out[unsafe_offset=x + k] = UInt8((cr0 * yr + cg0 * yg + cb0 * yb + y_off).clamp(0.0, 255.0))
            var cr1 = r1[unsafe_offset=x + k].clamp(0.0, 1.0)
            var cg1 = g1[unsafe_offset=x + k].clamp(0.0, 1.0)
            var cb1 = b1[unsafe_offset=x + k].clamp(0.0, 1.0)
            y1_out[unsafe_offset=x + k] = UInt8((cr1 * yr + cg1 * yg + cb1 * yb + y_off).clamp(0.0, 255.0))

        var ra = (
            r0[unsafe_offset=x].clamp(0.0, 1.0)
            + r0[unsafe_offset=x + 1].clamp(0.0, 1.0)
            + r1[unsafe_offset=x].clamp(0.0, 1.0)
            + r1[unsafe_offset=x + 1].clamp(0.0, 1.0)
        ) * 0.25
        var ga = (
            g0[unsafe_offset=x].clamp(0.0, 1.0)
            + g0[unsafe_offset=x + 1].clamp(0.0, 1.0)
            + g1[unsafe_offset=x].clamp(0.0, 1.0)
            + g1[unsafe_offset=x + 1].clamp(0.0, 1.0)
        ) * 0.25
        var ba = (
            b0[unsafe_offset=x].clamp(0.0, 1.0)
            + b0[unsafe_offset=x + 1].clamp(0.0, 1.0)
            + b1[unsafe_offset=x].clamp(0.0, 1.0)
            + b1[unsafe_offset=x + 1].clamp(0.0, 1.0)
        ) * 0.25
        u_out[unsafe_offset=x >> 1] = UInt8((ra * ur + ga * ug + ba * ub + 128.5).clamp(0.0, 255.0))
        v_out[unsafe_offset=x >> 1] = UInt8((ra * vr + ga * vg + ba * vb + 128.5).clamp(0.0, 255.0))
        x += 2


@always_inline
def store_rgb_row_packed(
    r: Pointer[Float32, ImmutAnyOrigin],
    g: Pointer[Float32, ImmutAnyOrigin],
    b: Pointer[Float32, ImmutAnyOrigin],
    dst: Pointer[UInt8, MutUntrackedOrigin],
    width: Int,
    channels: Int,
):
    var x = 0
    while x + 8 <= width:
        var rv = (r.unsafe_offset(x).unsafe_load[width=8]().clamp(0.0, 1.0) * 255.0 + 0.5).cast[DType.uint8]()
        var gv = (g.unsafe_offset(x).unsafe_load[width=8]().clamp(0.0, 1.0) * 255.0 + 0.5).cast[DType.uint8]()
        var bv = (b.unsafe_offset(x).unsafe_load[width=8]().clamp(0.0, 1.0) * 255.0 + 0.5).cast[DType.uint8]()
        var base = x * channels
        comptime for k in range(8):
            dst[unsafe_offset = base + k * channels + 0] = rv[k]
            dst[unsafe_offset = base + k * channels + 1] = gv[k]
            dst[unsafe_offset = base + k * channels + 2] = bv[k]
            if channels == 4:
                dst[unsafe_offset = base + k * channels + 3] = 255
        x += 8
    while x < width:
        var base = x * channels
        dst[unsafe_offset=base + 0] = UInt8(r[unsafe_offset=x].clamp(0.0, 1.0) * 255.0 + 0.5)
        dst[unsafe_offset=base + 1] = UInt8(g[unsafe_offset=x].clamp(0.0, 1.0) * 255.0 + 0.5)
        dst[unsafe_offset=base + 2] = UInt8(b[unsafe_offset=x].clamp(0.0, 1.0) * 255.0 + 0.5)
        if channels == 4:
            dst[unsafe_offset=base + 3] = 255
        x += 1
