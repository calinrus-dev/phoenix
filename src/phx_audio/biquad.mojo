"""Freestanding Float64-state Audio DSP: RBJ Biquad EQ, Stereo Width, ITU-R BS.1770-4 LUFS."""

from std.math import cos, log10, pow, sin, sqrt

comptime TWO_PI: Float64 = 6.28318530717958647692
comptime PI_F64: Float64 = 3.14159265358979323846
comptime MAX_BIQUADS: Int = 8


@fieldwise_init
struct BiquadCoeffs(Copyable, Movable, TrivialRegisterPassable):
    """Normalized Float64 biquad transfer coefficients for Transposed Direct Form II."""

    var b0: Float64
    var b1: Float64
    var b2: Float64
    var a1: Float64
    var a2: Float64

    @staticmethod
    @always_inline
    def bypass() -> Self:
        return Self(1.0, 0.0, 0.0, 0.0, 0.0)

    @staticmethod
    def low_pass(sample_rate: Float64, freq: Float64, q: Float64 = 0.70710678) -> Self:
        var fc = freq
        var nyq = 0.49 * sample_rate
        if fc < 10.0:
            fc = 10.0
        if fc > nyq:
            fc = nyq
        var w0 = TWO_PI * fc / sample_rate
        var cw = cos(w0)
        var sw = sin(w0)
        var alpha = sw / (2.0 * q)
        var b0 = 0.5 * (1.0 - cw)
        var b1 = 1.0 - cw
        var b2 = b0
        var a0 = 1.0 + alpha
        var a1 = -2.0 * cw
        var a2 = 1.0 - alpha
        var inv = 1.0 / a0
        return Self(b0 * inv, b1 * inv, b2 * inv, a1 * inv, a2 * inv)

    @staticmethod
    def high_pass(sample_rate: Float64, freq: Float64, q: Float64 = 0.70710678) -> Self:
        var fc = freq
        var nyq = 0.49 * sample_rate
        if fc < 10.0:
            fc = 10.0
        if fc > nyq:
            fc = nyq
        var w0 = TWO_PI * fc / sample_rate
        var cw = cos(w0)
        var sw = sin(w0)
        var alpha = sw / (2.0 * q)
        var b0 = 0.5 * (1.0 + cw)
        var b1 = -(1.0 + cw)
        var b2 = b0
        var a0 = 1.0 + alpha
        var a1 = -2.0 * cw
        var a2 = 1.0 - alpha
        var inv = 1.0 / a0
        return Self(b0 * inv, b1 * inv, b2 * inv, a1 * inv, a2 * inv)

    @staticmethod
    def low_shelf(sample_rate: Float64, freq: Float64, gain_db: Float64, q: Float64 = 0.70710678) -> Self:
        var A = pow(10.0, gain_db / 40.0)
        var w0 = TWO_PI * freq / sample_rate
        var cw = cos(w0)
        var sw = sin(w0)
        var alpha = sw / (2.0 * q)
        var two_sqA_alpha = 2.0 * sqrt(A) * alpha

        var b0 = A * ((A + 1.0) - (A - 1.0) * cw + two_sqA_alpha)
        var b1 = 2.0 * A * ((A - 1.0) - (A + 1.0) * cw)
        var b2 = A * ((A + 1.0) - (A - 1.0) * cw - two_sqA_alpha)
        var a0 = (A + 1.0) + (A - 1.0) * cw + two_sqA_alpha
        var a1 = -2.0 * ((A - 1.0) + (A + 1.0) * cw)
        var a2 = (A + 1.0) + (A - 1.0) * cw - two_sqA_alpha
        var inv = 1.0 / a0
        return Self(b0 * inv, b1 * inv, b2 * inv, a1 * inv, a2 * inv)

    @staticmethod
    def peaking(sample_rate: Float64, freq: Float64, gain_db: Float64, q: Float64 = 1.0) -> Self:
        var A = pow(10.0, gain_db / 40.0)
        var w0 = TWO_PI * freq / sample_rate
        var cw = cos(w0)
        var sw = sin(w0)
        var alpha = sw / (2.0 * q)

        var b0 = 1.0 + alpha * A
        var b1 = -2.0 * cw
        var b2 = 1.0 - alpha * A
        var a0 = 1.0 + alpha / A
        var a1 = -2.0 * cw
        var a2 = 1.0 - alpha / A
        var inv = 1.0 / a0
        return Self(b0 * inv, b1 * inv, b2 * inv, a1 * inv, a2 * inv)

    @staticmethod
    def high_shelf(sample_rate: Float64, freq: Float64, gain_db: Float64, q: Float64 = 0.70710678) -> Self:
        var A = pow(10.0, gain_db / 40.0)
        var w0 = TWO_PI * freq / sample_rate
        var cw = cos(w0)
        var sw = sin(w0)
        var alpha = sw / (2.0 * q)
        var two_sqA_alpha = 2.0 * sqrt(A) * alpha

        var b0 = A * ((A + 1.0) + (A - 1.0) * cw + two_sqA_alpha)
        var b1 = -2.0 * A * ((A - 1.0) + (A + 1.0) * cw)
        var b2 = A * ((A + 1.0) + (A - 1.0) * cw - two_sqA_alpha)
        var a0 = (A + 1.0) - (A - 1.0) * cw + two_sqA_alpha
        var a1 = 2.0 * ((A - 1.0) - (A + 1.0) * cw)
        var a2 = (A + 1.0) - (A - 1.0) * cw - two_sqA_alpha
        var inv = 1.0 / a0
        return Self(b0 * inv, b1 * inv, b2 * inv, a1 * inv, a2 * inv)

    @staticmethod
    def k_weight_shelf(sample_rate: Float64) -> Self:
        """ITU-R BS.1770-4 Stage 1 (+4 dB acoustic head pre-filter). Exact at 48 kHz + bilinear prototype."""
        if sample_rate > 47999.0 and sample_rate < 48001.0:
            return Self(
                1.53512485958697,
                -2.69169618940638,
                1.19839281085285,
                -1.69065929318241,
                0.73248077421585,
            )
        var db: Float64 = 3.999843853973347
        var f0: Float64 = 1681.974450955533
        var q: Float64 = 0.7071752369554196
        var k = sin(PI_F64 * f0 / sample_rate) / cos(PI_F64 * f0 / sample_rate)
        var vh = pow(10.0, db / 20.0)
        var vb = pow(vh, 0.4996667741545416)
        var a0 = 1.0 + k / q + k * k
        var b0 = (vh + vb * k / q + k * k) / a0
        var b1 = 2.0 * (k * k - vh) / a0
        var b2 = (vh - vb * k / q + k * k) / a0
        var a1 = 2.0 * (k * k - 1.0) / a0
        var a2 = (1.0 - k / q + k * k) / a0
        return Self(b0, b1, b2, a1, a2)

    @staticmethod
    def k_weight_highpass(sample_rate: Float64) -> Self:
        """ITU-R BS.1770-4 Stage 2 (38 Hz RLB high-pass). Exact at 48 kHz + bilinear prototype."""
        if sample_rate > 47999.0 and sample_rate < 48001.0:
            return Self(
                1.0,
                -2.0,
                1.0,
                -1.99004745483398,
                0.99007225036621,
            )
        var f0: Float64 = 38.13547087602444
        var q: Float64 = 0.5003270373238773
        var k = sin(PI_F64 * f0 / sample_rate) / cos(PI_F64 * f0 / sample_rate)
        var a0 = 1.0 + k / q + k * k
        var a1 = 2.0 * (k * k - 1.0) / a0
        var a2 = (1.0 - k / q + k * k) / a0
        return Self(1.0, -2.0, 1.0, a1, a2)


@fieldwise_init
struct AudioMetrics(Copyable, Movable, TrivialRegisterPassable):
    var peak_linear: Float64
    var peak_dbfs: Float64
    var rms_dbfs: Float64
    var integrated_lufs: Float64
    var frames_processed: Int


struct FusedAudioPlan(Copyable, Movable):
    """Single-pass fused audio pipeline plan (gain + biquad cascade + stereo width + BS.1770-4 LUFS)."""

    var gain_linear: Float64
    var width: Float64
    var measure_lufs: Bool
    var biquads: List[BiquadCoeffs]

    def __init__(
        out self,
        gain_db: Float64 = 0.0,
        width: Float64 = 1.0,
        measure_lufs: Bool = True,
    ):
        self.gain_linear = pow(10.0, gain_db / 20.0)
        self.width = width
        self.measure_lufs = measure_lufs
        self.biquads = List[BiquadCoeffs]()

    def add_biquad(mut self, c: BiquadCoeffs) raises:
        if len(self.biquads) >= MAX_BIQUADS:
            raise Error("FusedAudioPlan exceeded MAX_BIQUADS (8)")
        self.biquads.append(c)


def _compute_gated_lufs(ref block_ms: List[Float64]) -> Float64:
    """Computes ITU-R BS.1770-4 integrated gated loudness from 100 ms sub-block mean-squares."""
    var n = len(block_ms)
    if n < 4:
        if n == 0:
            return -120.0
        var s: Float64 = 0.0
        for i in range(n):
            s += block_ms[i]
        var avg = s / Float64(n)
        return (-0.691 + 10.0 * log10(avg)) if avg > 1e-12 else -120.0

    var num_win = n - 3
    var win_power = List[Float64](length=num_win, fill=0.0)
    var abs_thresh = pow(10.0, (-70.0 + 0.691) / 10.0)
    var abs_sum: Float64 = 0.0
    var abs_count: Int = 0

    for i in range(num_win):
        var p = 0.25 * (block_ms[i] + block_ms[i + 1] + block_ms[i + 2] + block_ms[i + 3])
        win_power[i] = p
        if p > abs_thresh:
            abs_sum += p
            abs_count += 1

    if abs_count == 0:
        return -120.0

    var ungated_lufs = -0.691 + 10.0 * log10(abs_sum / Float64(abs_count))
    var rel_thresh = pow(10.0, ((ungated_lufs - 10.0) + 0.691) / 10.0)

    var rel_sum: Float64 = 0.0
    var rel_count: Int = 0
    for i in range(num_win):
        var p = win_power[i]
        if p > abs_thresh and p > rel_thresh:
            rel_sum += p
            rel_count += 1

    if rel_count == 0:
        return ungated_lufs
    return -0.691 + 10.0 * log10(rel_sum / Float64(rel_count))


def execute_fused_audio_f32(
    src_addr: Int,
    dst_addr: Int,
    num_frames: Int,
    channels: Int,
    sample_rate: Int,
    ref plan: FusedAudioPlan,
) raises -> AudioMetrics:
    """Runs gain + Float64 biquad cascade + stereo width + Peak/RMS/BS.1770-4 LUFS in 1 memory pass."""
    if channels <= 0 or sample_rate <= 0:
        raise Error("Invalid audio channels or sample_rate")

    var src = Pointer[Float32, ImmutAnyOrigin](unsafe_from_address=src_addr)
    var dst = Pointer[Float32, MutUntrackedOrigin](unsafe_from_address=dst_addr)

    var nbq = len(plan.biquads)
    var k1 = BiquadCoeffs.k_weight_shelf(Float64(sample_rate))
    var k2 = BiquadCoeffs.k_weight_highpass(Float64(sample_rate))
    var hop = sample_rate // 10
    if hop < 1:
        hop = 1

    var peak_sq: Float64 = 0.0
    var sum_sq: Float64 = 0.0
    var block_ms = List[Float64](capacity=(num_frames // hop) + 2)

    if channels == 2:
        var eq_z1 = List[SIMD[DType.float64, 2]](length=MAX_BIQUADS, fill=SIMD[DType.float64, 2](0.0))
        var eq_z2 = List[SIMD[DType.float64, 2]](length=MAX_BIQUADS, fill=SIMD[DType.float64, 2](0.0))
        var kw1_z1 = SIMD[DType.float64, 2](0.0)
        var kw1_z2 = SIMD[DType.float64, 2](0.0)
        var kw2_z1 = SIMD[DType.float64, 2](0.0)
        var kw2_z2 = SIMD[DType.float64, 2](0.0)

        var gain_v = SIMD[DType.float64, 2](plan.gain_linear)
        var use_width = plan.width < 0.999999 or plan.width > 1.000001
        var w_half = 0.5 * plan.width
        var sub_acc: Float64 = 0.0
        var sub_cnt: Int = 0
        var inv_hop = 1.0 / Float64(hop)

        for i in range(num_frames):
            var off = i * 2
            var s = src.unsafe_offset(off).unsafe_load[width=2]().cast[DType.float64]() * gain_v

            for b in range(nbq):
                var c = plan.biquads[b]
                var y = s * c.b0 + eq_z1[b]
                eq_z1[b] = s * c.b1 - y * c.a1 + eq_z2[b]
                eq_z2[b] = s * c.b2 - y * c.a2
                s = y

            if use_width:
                var mid = 0.5 * (s[0] + s[1])
                var side = w_half * (s[0] - s[1])
                s = SIMD[DType.float64, 2](mid + side, mid - side)

            dst.unsafe_offset(off).unsafe_store(s.cast[DType.float32]())

            var sq = s * s
            var max_c = sq[0] if sq[0] > sq[1] else sq[1]
            if max_c > peak_sq:
                peak_sq = max_c
            sum_sq += sq[0] + sq[1]

            if plan.measure_lufs:
                var y1 = s * k1.b0 + kw1_z1
                kw1_z1 = s * k1.b1 - y1 * k1.a1 + kw1_z2
                kw1_z2 = s * k1.b2 - y1 * k1.a2

                var y2 = y1 * k2.b0 + kw2_z1
                kw2_z1 = y1 * k2.b1 - y2 * k2.a1 + kw2_z2
                kw2_z2 = y1 * k2.b2 - y2 * k2.a2

                var ksq = y2 * y2
                sub_acc += ksq[0] + ksq[1]
                sub_cnt += 1
                if sub_cnt == hop:
                    block_ms.append(sub_acc * inv_hop)
                    sub_acc = 0.0
                    sub_cnt = 0
    else:
        var eq_z1 = List[Float64](length=MAX_BIQUADS * channels, fill=0.0)
        var eq_z2 = List[Float64](length=MAX_BIQUADS * channels, fill=0.0)
        var kw1_z1 = List[Float64](length=channels, fill=0.0)
        var kw1_z2 = List[Float64](length=channels, fill=0.0)
        var kw2_z1 = List[Float64](length=channels, fill=0.0)
        var kw2_z2 = List[Float64](length=channels, fill=0.0)

        var sub_acc: Float64 = 0.0
        var sub_cnt: Int = 0
        var inv_hop = 1.0 / Float64(hop)

        for i in range(num_frames):
            var base = i * channels
            for ch in range(channels):
                var s = Float64(src[unsafe_offset=base + ch]) * plan.gain_linear
                for b in range(nbq):
                    var c = plan.biquads[b]
                    var idx = b * channels + ch
                    var y = s * c.b0 + eq_z1[idx]
                    eq_z1[idx] = s * c.b1 - y * c.a1 + eq_z2[idx]
                    eq_z2[idx] = s * c.b2 - y * c.a2
                    s = y
                dst[unsafe_offset=base + ch] = Float32(s)
                var sq = s * s
                if sq > peak_sq:
                    peak_sq = sq
                sum_sq += sq
                if plan.measure_lufs:
                    var y1 = s * k1.b0 + kw1_z1[ch]
                    kw1_z1[ch] = s * k1.b1 - y1 * k1.a1 + kw1_z2[ch]
                    kw1_z2[ch] = s * k1.b2 - y1 * k1.a2
                    var y2 = y1 * k2.b0 + kw2_z1[ch]
                    kw2_z1[ch] = y1 * k2.b1 - y2 * k2.a1 + kw2_z2[ch]
                    kw2_z2[ch] = y1 * k2.b2 - y2 * k2.a2
                    var g_w: Float64 = 1.0
                    if channels == 6 and ch == 3:
                        g_w = 0.0
                    elif channels == 6 and (ch == 4 or ch == 5):
                        g_w = 1.41
                    sub_acc += g_w * y2 * y2
            if plan.measure_lufs:
                sub_cnt += 1
                if sub_cnt == hop:
                    block_ms.append(sub_acc * inv_hop)
                    sub_acc = 0.0
                    sub_cnt = 0

    var peak_lin = sqrt(peak_sq)
    var peak_db = 20.0 * log10(peak_lin) if peak_lin > 1e-12 else -120.0
    var total_samples = Float64(num_frames * channels)
    var rms = sqrt(sum_sq / total_samples) if total_samples > 0.0 else 0.0
    var rms_db = 20.0 * log10(rms) if rms > 1e-12 else -120.0
    var lufs = _compute_gated_lufs(block_ms) if plan.measure_lufs else -120.0
    return AudioMetrics(peak_lin, peak_db, rms_db, lufs, num_frames)
