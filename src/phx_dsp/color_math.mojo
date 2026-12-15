"""Device-agnostic ITU-R color math, overflow-proof Int16 SIMD YUV<->RGB, affine grading, and gamma LUTs."""

from std.math import pow
from phx_core import (
    MATRIX_BT2020,
    MATRIX_BT601,
    MATRIX_BT709,
    RANGE_FULL,
    RANGE_LIMITED,
)


@fieldwise_init
struct ColorCoeffs(Copyable, Movable, TrivialRegisterPassable):
    """Exact Float32 ITU-R YUV <-> RGB conversion coefficients in normalized [0, 255] byte scale."""

    # Forward YUV -> RGB:
    # R = y_scale * (Y - y_off) + r_v * (V - 128)
    # G = y_scale * (Y - y_off) + g_u * (U - 128) + g_v * (V - 128)
    # B = y_scale * (Y - y_off) + b_u * (U - 128)
    var y_off: Float32
    var y_scale: Float32
    var r_v: Float32
    var g_u: Float32
    var g_v: Float32
    var b_u: Float32

    # Inverse RGB [0..255] -> YUV [0..255]:
    var y_r: Float32
    var y_g: Float32
    var y_b: Float32
    var u_r: Float32
    var u_g: Float32
    var u_b: Float32
    var v_r: Float32
    var v_g: Float32
    var v_b: Float32

    @staticmethod
    def for_spec(matrix: Int32, color_range: Int32) -> Self:
        var kr: Float64 = 0.2126
        var kb: Float64 = 0.0722
        if matrix == MATRIX_BT601:
            kr = 0.299
            kb = 0.114
        elif matrix == MATRIX_BT2020:
            kr = 0.2627
            kb = 0.0593
        var kg: Float64 = 1.0 - kr - kb

        var y_off_d: Float64 = 16.0 if color_range == RANGE_LIMITED else 0.0
        var y_excursion: Float64 = 219.0 if color_range == RANGE_LIMITED else 255.0
        var c_excursion: Float64 = 224.0 if color_range == RANGE_LIMITED else 255.0

        var ys = 255.0 / y_excursion
        var cs = 255.0 / c_excursion

        var rv = cs * 2.0 * (1.0 - kr)
        var gu = -cs * 2.0 * kb * (1.0 - kb) / kg
        var gv = -cs * 2.0 * kr * (1.0 - kr) / kg
        var bu = cs * 2.0 * (1.0 - kb)

        var y_inv = y_excursion / 255.0
        var c_inv = c_excursion / 255.0
        var yr = y_inv * kr
        var yg = y_inv * kg
        var yb = y_inv * kb

        var u_scale = c_inv / (2.0 * (1.0 - kb))
        var v_scale = c_inv / (2.0 * (1.0 - kr))
        var ur = -kr * u_scale
        var ug = -kg * u_scale
        var ub = (1.0 - kb) * u_scale
        var vr = (1.0 - kr) * v_scale
        var vg = -kg * v_scale
        var vb = -kb * v_scale

        return Self(
            Float32(y_off_d),
            Float32(ys),
            Float32(rv),
            Float32(gu),
            Float32(gv),
            Float32(bu),
            Float32(yr),
            Float32(yg),
            Float32(yb),
            Float32(ur),
            Float32(ug),
            Float32(ub),
            Float32(vr),
            Float32(vg),
            Float32(vb),
        )


@always_inline
def _round_i16(x: Float64) -> Int16:
    if x >= 0.0:
        return Int16(Int(x + 0.5))
    return Int16(Int(x - 0.5))


@fieldwise_init
struct FixedYuvCoeffs(Copyable, Movable, TrivialRegisterPassable):
    """Overflow-proof Int16 Q6/Q7 -> Q5 rounded high-multiply YUV -> RGB coefficients.

    Inputs are pre-scaled as:
      y6 = (Y - y_off) << 6     in [-1024, 15296]
      u7 = (U - 128)   << 7     in [-16384, 16256]
      v7 = (V - 128)   << 7     in [-16384, 16256]
    With Q14 for c_y and Q13 for chroma coeffs, mulhrs(a, b) = (a*b + 16384) >> 15
    yields Q5 intermediates whose worst-case sum across all [0, 255]^3 inputs is
    17,611 < 32,767 (zero Int16 overflow even for super-white/super-black values).
    """

    var y_off: Int16
    var c_y: Int16
    var c_rv: Int16
    var c_gu: Int16
    var c_gv: Int16
    var c_bu: Int16

    @staticmethod
    def for_spec(matrix: Int32, color_range: Int32) -> Self:
        var fc = ColorCoeffs.for_spec(matrix, color_range)
        return Self(
            Int16(Int(fc.y_off)),
            _round_i16(Float64(fc.y_scale) * 16384.0),
            _round_i16(Float64(fc.r_v) * 8192.0),
            _round_i16(Float64(fc.g_u) * 8192.0),
            _round_i16(Float64(fc.g_v) * 8192.0),
            _round_i16(Float64(fc.b_u) * 8192.0),
        )


@always_inline
def mulhrs_i16[W: Int](
    a: SIMD[DType.int16, W], b: SIMD[DType.int16, W]
) -> SIMD[DType.int16, W]:
    """Exact rounded high-multiply `(Int32(a) * Int32(b) + 16384) >> 15` (AVX2 vpmulhrsw semantics)."""
    var prod = a.cast[DType.int32]() * b.cast[DType.int32]()
    return ((prod + 16384) >> 15).cast[DType.int16]()


@always_inline
def yuv_to_rgb_i16_simd[W: Int](
    y_u8: SIMD[DType.uint8, W],
    u_u8: SIMD[DType.uint8, W],
    v_u8: SIMD[DType.uint8, W],
    c: FixedYuvCoeffs,
) -> Tuple[SIMD[DType.uint8, W], SIMD[DType.uint8, W], SIMD[DType.uint8, W]]:
    """Overflow-proof Int16 SIMD YUV -> RGB conversion with exact Q5 rounding."""
    var y6 = (y_u8.cast[DType.int16]() - c.y_off) << 6
    var u7 = (u_u8.cast[DType.int16]() - 128) << 7
    var v7 = (v_u8.cast[DType.int16]() - 128) << 7

    var yt = mulhrs_i16(y6, SIMD[DType.int16, W](c.c_y))
    var r_q5 = yt + mulhrs_i16(v7, SIMD[DType.int16, W](c.c_rv))
    var g_q5 = (
        yt
        + mulhrs_i16(u7, SIMD[DType.int16, W](c.c_gu))
        + mulhrs_i16(v7, SIMD[DType.int16, W](c.c_gv))
    )
    var b_q5 = yt + mulhrs_i16(u7, SIMD[DType.int16, W](c.c_bu))

    var r = ((r_q5 + 16) >> 5).clamp(0, 255).cast[DType.uint8]()
    var g = ((g_q5 + 16) >> 5).clamp(0, 255).cast[DType.uint8]()
    var b = ((b_q5 + 16) >> 5).clamp(0, 255).cast[DType.uint8]()
    return (r, g, b)


def yuv_to_rgb_f64_ref(
    y: Int, u: Int, v: Int, matrix: Int32, color_range: Int32
) -> Tuple[Int, Int, Int]:
    """Exact Float64 reference YUV -> RGB for verifying SIMD accuracy across [0, 255]^3."""
    var kr: Float64 = 0.2126
    var kb: Float64 = 0.0722
    if matrix == MATRIX_BT601:
        kr = 0.299
        kb = 0.114
    elif matrix == MATRIX_BT2020:
        kr = 0.2627
        kb = 0.0593
    var kg = 1.0 - kr - kb

    var y_off = 16.0 if color_range == RANGE_LIMITED else 0.0
    var ys = 255.0 / (219.0 if color_range == RANGE_LIMITED else 255.0)
    var cs = 255.0 / (224.0 if color_range == RANGE_LIMITED else 255.0)

    var yy = (Float64(y) - y_off) * ys
    var uu = Float64(u) - 128.0
    var vv = Float64(v) - 128.0

    var r = yy + cs * 2.0 * (1.0 - kr) * vv
    var g = yy - cs * (2.0 * kb * (1.0 - kb) / kg) * uu - cs * (2.0 * kr * (1.0 - kr) / kg) * vv
    var b = yy + cs * 2.0 * (1.0 - kb) * uu

    def clamp_round(val: Float64) -> Int:
        var iv = Int(val + 0.5) if val >= 0.0 else 0
        if iv < 0:
            return 0
        if iv > 255:
            return 255
        return iv

    return (clamp_round(r), clamp_round(g), clamp_round(b))


@fieldwise_init
struct AffineRgb3x4(Copyable, Movable, TrivialRegisterPassable):
    """Collapsed 3x4 affine color transform in normalized [0, 1] RGB space.

    out_r = m00*r + m01*g + m02*b + b0
    out_g = m10*r + m11*g + m12*b + b1
    out_b = m20*r + m21*g + m22*b + b2
    """

    var m00: Float32
    var m01: Float32
    var m02: Float32
    var b0: Float32
    var m10: Float32
    var m11: Float32
    var m12: Float32
    var b1: Float32
    var m20: Float32
    var m21: Float32
    var m22: Float32
    var b2: Float32
    var is_identity: Bool

    @staticmethod
    @always_inline
    def identity() -> Self:
        return Self(
            1.0, 0.0, 0.0, 0.0,
            0.0, 1.0, 0.0, 0.0,
            0.0, 0.0, 1.0, 0.0,
            True,
        )

    @staticmethod
    @always_inline
    def from_grade(gain: Float32, bias: Float32, contrast: Float32) -> Self:
        """Matches exact RGB formula: out = (x * gain + bias - 0.5) * contrast + 0.5."""
        var s = gain * contrast
        var t = (bias - 0.5) * contrast + 0.5
        var is_id = (
            s > 0.999999 and s < 1.000001 and t > -0.000001 and t < 0.000001
        )
        return Self(
            s, 0.0, 0.0, t,
            0.0, s, 0.0, t,
            0.0, 0.0, s, t,
            is_id,
        )

    @always_inline
    def compose(self, next_op: Self) -> Self:
        """Algebraically collapses `next_op(self(rgb))` into a single 3x4 matrix."""
        if self.is_identity:
            return next_op
        if next_op.is_identity:
            return self
        var n00 = next_op.m00 * self.m00 + next_op.m01 * self.m10 + next_op.m02 * self.m20
        var n01 = next_op.m00 * self.m01 + next_op.m01 * self.m11 + next_op.m02 * self.m21
        var n02 = next_op.m00 * self.m02 + next_op.m01 * self.m12 + next_op.m02 * self.m22
        var nb0 = next_op.m00 * self.b0 + next_op.m01 * self.b1 + next_op.m02 * self.b2 + next_op.b0

        var n10 = next_op.m10 * self.m00 + next_op.m11 * self.m10 + next_op.m12 * self.m20
        var n11 = next_op.m10 * self.m01 + next_op.m11 * self.m11 + next_op.m12 * self.m21
        var n12 = next_op.m10 * self.m02 + next_op.m11 * self.m12 + next_op.m12 * self.m22
        var nb1 = next_op.m10 * self.b0 + next_op.m11 * self.b1 + next_op.m12 * self.b2 + next_op.b1

        var n20 = next_op.m20 * self.m00 + next_op.m21 * self.m10 + next_op.m22 * self.m20
        var n21 = next_op.m20 * self.m01 + next_op.m21 * self.m11 + next_op.m22 * self.m21
        var n22 = next_op.m20 * self.m02 + next_op.m21 * self.m12 + next_op.m22 * self.m22
        var nb2 = next_op.m20 * self.b0 + next_op.m21 * self.b1 + next_op.m22 * self.b2 + next_op.b2

        return Self(n00, n01, n02, nb0, n10, n11, n12, nb1, n20, n21, n22, nb2, False)

    @always_inline
    def is_diagonal(self) -> Bool:
        return (
            self.m01 == 0.0
            and self.m02 == 0.0
            and self.m10 == 0.0
            and self.m12 == 0.0
            and self.m20 == 0.0
            and self.m21 == 0.0
        )

    @always_inline
    def apply_simd[W: Int](
        self,
        r: SIMD[DType.float32, W],
        g: SIMD[DType.float32, W],
        b: SIMD[DType.float32, W],
    ) -> Tuple[SIMD[DType.float32, W], SIMD[DType.float32, W], SIMD[DType.float32, W]]:
        if self.is_identity:
            return (r, g, b)
        if self.is_diagonal():
            return (
                r.fma(self.m00, self.b0),
                g.fma(self.m11, self.b1),
                b.fma(self.m22, self.b2),
            )
        var nr = r * self.m00 + g * self.m01 + b * self.m02 + self.b0
        var ng = r * self.m10 + g * self.m11 + b * self.m12 + self.b1
        var nb = r * self.m20 + g * self.m21 + b * self.m22 + self.b2
        return (nr, ng, nb)


comptime GAMMA_LUT_SIZE: Int = 4096


struct GammaLut(Copyable, Movable):
    """4096-entry Float32 transfer LUT (16 KiB, fits L1d) with linear interpolation (<0.02 LSB)."""

    var table: List[Float32]
    var active: Bool
    var gamma: Float32
    var clamp_min: Float32
    var clamp_max: Float32

    def __init__(
        out self,
        gamma: Float32 = 1.0,
        clamp_min: Float32 = 0.0,
        clamp_max: Float32 = 1.0,
    ):
        self.gamma = gamma
        self.clamp_min = clamp_min
        self.clamp_max = clamp_max
        var is_id = (
            gamma > 0.999999
            and gamma < 1.000001
            and clamp_min <= 0.0
            and clamp_max >= 1.0
        )
        self.active = not is_id
        self.table = List[Float32](length=GAMMA_LUT_SIZE + 1, fill=0.0)
        var inv_n = Float64(1.0) / Float64(GAMMA_LUT_SIZE)
        for i in range(GAMMA_LUT_SIZE + 1):
            var x = Float64(i) * inv_n
            if x < Float64(clamp_min):
                x = Float64(clamp_min)
            if x > Float64(clamp_max):
                x = Float64(clamp_max)
            var y = pow(x, Float64(gamma)) if x > 0.0 else 0.0
            self.table[i] = Float32(y)

    @always_inline
    def eval_scalar(self, x: Float32) -> Float32:
        if not self.active:
            return x.clamp(0.0, 1.0)
        var xc = x.clamp(0.0, 1.0)
        var pos = xc * Float32(GAMMA_LUT_SIZE)
        var idx = Int(pos)
        if idx >= GAMMA_LUT_SIZE:
            return self.table[GAMMA_LUT_SIZE]
        var frac = pos - Float32(idx)
        var v0 = self.table[idx]
        var v1 = self.table[idx + 1]
        return v0 + (v1 - v0) * frac

    @always_inline
    def ptr(self) -> Pointer[Float32, ImmutAnyOrigin]:
        return Pointer[Float32, ImmutAnyOrigin](
            unsafe_from_address=Int(self.table.unsafe_ptr())
        )
