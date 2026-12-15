"""Exact rational arithmetic and Int128 overflow-safe media timestamp rescaling."""

comptime ROUND_FLOOR: Int32 = 0
comptime ROUND_NEAREST: Int32 = 1
comptime ROUND_CEIL: Int32 = 2


@always_inline
def gcd_i64(a_in: Int64, b_in: Int64) -> Int64:
    var a: Int64 = -a_in if a_in < 0 else a_in
    var b: Int64 = -b_in if b_in < 0 else b_in
    while b != 0:
        var t = a % b
        a = b
        b = t
    return a if a != 0 else 1


@always_inline
def _div_round_i128(num: Int128, den: Int128, mode: Int32) -> Int128:
    """Exact integer division with explicit FLOOR, NEAREST (half away from zero), or CEIL."""
    var d = den
    var n = num
    if d < 0:
        d = -d
        n = -n
    if mode == ROUND_FLOOR:
        var q = n // d
        var r = n % d
        if r != 0 and ((r < 0) != (d < 0)):
            q -= 1
        return q
    if mode == ROUND_CEIL:
        var q = n // d
        var r = n % d
        if r != 0 and ((r > 0) == (d > 0)):
            q += 1
        return q
    # ROUND_NEAREST (symmetric half away from zero)
    var half = d // 2
    if n >= 0:
        return (n + half) // d
    return -((-n + half) // d)


@fieldwise_init
struct Rational64(Copyable, Movable, TrivialRegisterPassable):
    """Exact 64-bit rational for timebases, frame rates, and sample aspect ratios."""

    var num: Int64
    var den: Int64

    @staticmethod
    @always_inline
    def normalized(num: Int64, den: Int64) -> Self:
        if den == 0:
            return Self(0, 0)
        if num == 0:
            return Self(0, 1)
        var n = num
        var d = den
        if d < 0:
            n = -n
            d = -d
        var g = gcd_i64(n, d)
        return Self(n // g, d // g)

    @always_inline
    def is_valid(self) -> Bool:
        return self.den > 0

    @always_inline
    def to_float64(self) -> Float64:
        if self.den == 0:
            return 0.0
        return Float64(self.num) / Float64(self.den)

    @always_inline
    def inverted(self) -> Self:
        return Self.normalized(self.den, self.num)

    @always_inline
    def equals(self, other: Self) -> Bool:
        return Int128(self.num) * Int128(other.den) == Int128(other.num) * Int128(self.den)

    def to_string(self) -> String:
        return String(self.num) + "/" + String(self.den)


@always_inline
def rescale_ts(
    ts: Int64,
    src_tb: Rational64,
    dst_tb: Rational64,
    mode: Int32 = ROUND_NEAREST,
) -> Int64:
    """Rescales timestamp `ts` from `src_tb` to `dst_tb` using Int128 intermediates."""
    if not src_tb.is_valid() or not dst_tb.is_valid() or dst_tb.num == 0:
        return 0
    # result = ts * (src_tb.num / src_tb.den) / (dst_tb.num / dst_tb.den)
    #        = (ts * src_tb.num * dst_tb.den) / (src_tb.den * dst_tb.num)
    var num = Int128(ts) * Int128(src_tb.num) * Int128(dst_tb.den)
    var den = Int128(src_tb.den) * Int128(dst_tb.num)
    return Int64(_div_round_i128(num, den, mode))


comptime TB_90KHZ = Rational64(1, 90000)
comptime TB_48KHZ = Rational64(1, 48000)
comptime TB_NTSC_30 = Rational64(1001, 30000)
comptime TB_NSEC = Rational64(1, 1000000000)
comptime TB_USEC = Rational64(1, 1000000)
