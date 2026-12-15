"""Freestanding Zero-Heap Float64-state Audio DSP: RBJ Biquad EQ, Stereo Width, ITU-R BS.1770-4 LUFS."""

from std.math import cos, log10, pow, sin, sqrt
from std.memory import stack_allocation
from std.utils import StaticTuple
from .arena import (
    AudioArena,
    PHX_AUD_ERR_CAPACITY,
    PHX_AUD_ERR_INVALID,
    PHX_AUD_OK,
    align_up,
    sanitize_f64_scalar,
)

comptime TWO_PI: Float64 = 6.28318530717958647692
comptime PI_F64: Float64 = 3.14159265358979323846
comptime MAX_BIQUADS: Int = 8
comptime MAX_FUSED_CH: Int = 8
# Up to 1024 x 100 ms sub-blocks (102.4 s) in zero-heap stack/inline mode; unlimited via AudioArena.
comptime LUFS_INLINE_BLOCKS: Int = 1024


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
        var sr = sample_rate if sample_rate > 100.0 else 48000.0
        var fc = freq
        var nyq = 0.49 * sr
        if fc < 10.0:
            fc = 10.0
        if fc > nyq:
            fc = nyq
        var qq = q if q > 0.05 else 0.05
        var w0 = TWO_PI * fc / sr
        var cw = cos(w0)
        var sw = sin(w0)
        var alpha = sw / (2.0 * qq)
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
        var sr = sample_rate if sample_rate > 100.0 else 48000.0
        var fc = freq
        var nyq = 0.49 * sr
        if fc < 10.0:
            fc = 10.0
        if fc > nyq:
            fc = nyq
        var qq = q if q > 0.05 else 0.05
        var w0 = TWO_PI * fc / sr
        var cw = cos(w0)
        var sw = sin(w0)
        var alpha = sw / (2.0 * qq)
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
        var sr = sample_rate if sample_rate > 100.0 else 48000.0
        var qq = q if q > 0.05 else 0.05
        var A = pow(10.0, gain_db / 40.0)
        var w0 = TWO_PI * freq / sr
        var cw = cos(w0)
        var sw = sin(w0)
        var alpha = sw / (2.0 * qq)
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
        var sr = sample_rate if sample_rate > 100.0 else 48000.0
        var qq = q if q > 0.05 else 0.05
        var A = pow(10.0, gain_db / 40.0)
        var w0 = TWO_PI * freq / sr
        var cw = cos(w0)
        var sw = sin(w0)
        var alpha = sw / (2.0 * qq)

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
        var sr = sample_rate if sample_rate > 100.0 else 48000.0
        var qq = q if q > 0.05 else 0.05
        var A = pow(10.0, gain_db / 40.0)
        var w0 = TWO_PI * freq / sr
        var cw = cos(w0)
        var sw = sin(w0)
        var alpha = sw / (2.0 * qq)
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
        var sr = sample_rate if sample_rate > 100.0 else 48000.0
        var db: Float64 = 3.999843853973347
        var f0: Float64 = 1681.974450955533
        var q: Float64 = 0.7071752369554196
        var k = sin(PI_F64 * f0 / sr) / cos(PI_F64 * f0 / sr)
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
        var sr = sample_rate if sample_rate > 100.0 else 48000.0
        var f0: Float64 = 38.13547087602444
        var q: Float64 = 0.5003270373238773
        var k = sin(PI_F64 * f0 / sr) / cos(PI_F64 * f0 / sr)
        var a0 = 1.0 + k / q + k * k
        var a1 = 2.0 * (k * k - 1.0) / a0
        var a2 = (1.0 - k / q + k * k) / a0
        return Self(1.0, -2.0, 1.0, a1, a2)


struct BiquadStereoState(Copyable, Movable, TrivialRegisterPassable):
    """Zero-heap Float64 TDF-II stereo biquad filter state for RT bus EQ."""

    var coeffs: BiquadCoeffs
    var z1: SIMD[DType.float64, 2]
    var z2: SIMD[DType.float64, 2]

    def __init__(out self):
        self.coeffs = BiquadCoeffs.bypass()
        self.z1 = SIMD[DType.float64, 2](0.0)
        self.z2 = SIMD[DType.float64, 2](0.0)

    def __init__(out self, coeffs: BiquadCoeffs):
        self.coeffs = coeffs
        self.z1 = SIMD[DType.float64, 2](0.0)
        self.z2 = SIMD[DType.float64, 2](0.0)

    @always_inline
    def reset(mut self):
        self.z1 = SIMD[DType.float64, 2](0.0)
        self.z2 = SIMD[DType.float64, 2](0.0)

    @always_inline
    def set_coeffs(mut self, c: BiquadCoeffs):
        self.coeffs = c

    @always_inline
    def process_sample_pair(
        mut self, s: SIMD[DType.float64, 2]
    ) -> SIMD[DType.float64, 2]:
        var c = self.coeffs
        var y = s * c.b0 + self.z1
        self.z1 = s * c.b1 - y * c.a1 + self.z2
        self.z2 = s * c.b2 - y * c.a2
        return y

    def process_planar_stereo(
        mut self, left_addr: Int, right_addr: Int, num_frames: Int
    ):
        var lp = Pointer[Float32, MutUntrackedOrigin](unsafe_from_address=left_addr)
        var rp = Pointer[Float32, MutUntrackedOrigin](unsafe_from_address=right_addr)
        var c = self.coeffs
        var z1 = self.z1
        var z2 = self.z2
        for i in range(num_frames):
            var s = SIMD[DType.float64, 2](Float64(lp[unsafe_offset=i]), Float64(rp[unsafe_offset=i]))
            var y = s * c.b0 + z1
            z1 = s * c.b1 - y * c.a1 + z2
            z2 = s * c.b2 - y * c.a2
            lp[unsafe_offset=i] = Float32(y[0])
            rp[unsafe_offset=i] = Float32(y[1])
        self.z1 = SIMD[DType.float64, 2](sanitize_f64_scalar(z1[0]), sanitize_f64_scalar(z1[1]))
        self.z2 = SIMD[DType.float64, 2](sanitize_f64_scalar(z2[0]), sanitize_f64_scalar(z2[1]))


@fieldwise_init
struct AudioMetrics(Copyable, Movable, TrivialRegisterPassable):
    var peak_linear: Float64
    var peak_dbfs: Float64
    var rms_dbfs: Float64
    var integrated_lufs: Float64
    var frames_processed: Int
    var status: Int32


struct FusedAudioPlan(Copyable, Movable, TrivialRegisterPassable):
    """Zero-heap single-pass fused audio pipeline plan (gain + biquad cascade + width + BS.1770-4 LUFS)."""

    var gain_linear: Float64
    var width: Float64
    var measure_lufs: Bool
    var num_biquads: Int
    var biquads: StaticTuple[BiquadCoeffs, MAX_BIQUADS]

    def __init__(
        out self,
        gain_db: Float64 = 0.0,
        width: Float64 = 1.0,
        measure_lufs: Bool = True,
    ):
        self.gain_linear = pow(10.0, gain_db / 20.0)
        self.width = width
        self.measure_lufs = measure_lufs
        self.num_biquads = 0
        self.biquads = StaticTuple[BiquadCoeffs, MAX_BIQUADS](fill=BiquadCoeffs.bypass())

    def add_biquad(mut self, c: BiquadCoeffs) -> Int32:
        """Appends a biquad stage up to MAX_BIQUADS (8). Returns PHX_AUD_OK or PHX_AUD_ERR_CAPACITY."""
        if self.num_biquads >= MAX_BIQUADS:
            return PHX_AUD_ERR_CAPACITY
        self.biquads[self.num_biquads] = c
        self.num_biquads += 1
        return PHX_AUD_OK


def _compute_gated_lufs_ptr(block_ms_addr: Int, n: Int) -> Float64:
    """Computes ITU-R BS.1770-4 gated integrated loudness in-place over 100 ms sub-blocks (zero heap)."""
    if n <= 0 or block_ms_addr == 0:
        return -120.0
    var bptr = Pointer[Float64, ImmutAnyOrigin](unsafe_from_address=block_ms_addr)
    if n < 4:
        var s: Float64 = 0.0
        for i in range(n):
            s += bptr[unsafe_offset=i]
        var avg = s / Float64(n)
        return (-0.691 + 10.0 * log10(avg)) if avg > 1e-12 else -120.0

    var num_win = n - 3
    var abs_thresh = pow(10.0, (-70.0 + 0.691) / 10.0)
    var abs_sum: Float64 = 0.0
    var abs_count: Int = 0

    for i in range(num_win):
        var p = 0.25 * (
            bptr[unsafe_offset=i]
            + bptr[unsafe_offset=i + 1]
            + bptr[unsafe_offset=i + 2]
            + bptr[unsafe_offset=i + 3]
        )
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
        var p = 0.25 * (
            bptr[unsafe_offset=i]
            + bptr[unsafe_offset=i + 1]
            + bptr[unsafe_offset=i + 2]
            + bptr[unsafe_offset=i + 3]
        )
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
    lufs_scratch_addr: Int = 0,
    lufs_scratch_cap: Int = 0,
) -> AudioMetrics:
    """Runs gain + Float64 biquad cascade + stereo width + Peak/RMS/BS.1770-4 LUFS in 1 pass (zero heap)."""
    if channels <= 0 or channels > MAX_FUSED_CH or sample_rate <= 0 or num_frames < 0:
        return AudioMetrics(0.0, -120.0, -120.0, -120.0, 0, PHX_AUD_ERR_INVALID)
    if num_frames == 0:
        return AudioMetrics(0.0, -120.0, -120.0, -120.0, 0, PHX_AUD_OK)

    var src = Pointer[Float32, ImmutAnyOrigin](unsafe_from_address=src_addr)
    var dst = Pointer[Float32, MutUntrackedOrigin](unsafe_from_address=dst_addr)

    var nbq = plan.num_biquads
    var k1 = BiquadCoeffs.k_weight_shelf(Float64(sample_rate))
    var k2 = BiquadCoeffs.k_weight_highpass(Float64(sample_rate))
    var hop = sample_rate // 10
    if hop < 1:
        hop = 1

    var peak_sq: Float64 = 0.0
    var sum_sq: Float64 = 0.0

    # Zero-heap LUFS block storage: caller scratch buffer if supplied, else stack_allocation (<= 102.4 s).
    var inline_ptr = stack_allocation[LUFS_INLINE_BLOCKS, Float64]()
    var use_ext = lufs_scratch_addr != 0 and lufs_scratch_cap > 0
    var block_cap = lufs_scratch_cap if use_ext else LUFS_INLINE_BLOCKS
    var block_cnt: Int = 0
    var blk_addr = lufs_scratch_addr if use_ext else Int(inline_ptr)
    var blk_ptr = Pointer[Float64, MutUntrackedOrigin](unsafe_from_address=blk_addr)

    if channels == 2:
        var eq_z1 = StaticTuple[SIMD[DType.float64, 2], MAX_BIQUADS](fill=SIMD[DType.float64, 2](0.0))
        var eq_z2 = StaticTuple[SIMD[DType.float64, 2], MAX_BIQUADS](fill=SIMD[DType.float64, 2](0.0))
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
                    var ms_val = sub_acc * inv_hop
                    if block_cnt < block_cap:
                        blk_ptr[unsafe_offset=block_cnt] = ms_val
                        block_cnt += 1
                    sub_acc = 0.0
                    sub_cnt = 0
    else:
        var eq_z1 = StaticTuple[Float64, MAX_BIQUADS * MAX_FUSED_CH](fill=0.0)
        var eq_z2 = StaticTuple[Float64, MAX_BIQUADS * MAX_FUSED_CH](fill=0.0)
        var kw1_z1 = StaticTuple[Float64, MAX_FUSED_CH](fill=0.0)
        var kw1_z2 = StaticTuple[Float64, MAX_FUSED_CH](fill=0.0)
        var kw2_z1 = StaticTuple[Float64, MAX_FUSED_CH](fill=0.0)
        var kw2_z2 = StaticTuple[Float64, MAX_FUSED_CH](fill=0.0)

        var sub_acc: Float64 = 0.0
        var sub_cnt: Int = 0
        var inv_hop = 1.0 / Float64(hop)

        for i in range(num_frames):
            var base = i * channels
            for ch in range(channels):
                var s = Float64(src[unsafe_offset=base + ch]) * plan.gain_linear
                for b in range(nbq):
                    var c = plan.biquads[b]
                    var idx = b * MAX_FUSED_CH + ch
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
                    var ms_val = sub_acc * inv_hop
                    if block_cnt < block_cap:
                        blk_ptr[unsafe_offset=block_cnt] = ms_val
                        block_cnt += 1
                    sub_acc = 0.0
                    sub_cnt = 0

    var peak_lin = sqrt(peak_sq)
    var peak_db = 20.0 * log10(peak_lin) if peak_lin > 1e-12 else -120.0
    var total_samples = Float64(num_frames * channels)
    var rms = sqrt(sum_sq / total_samples) if total_samples > 0.0 else 0.0
    var rms_db = 20.0 * log10(rms) if rms > 1e-12 else -120.0
    var lufs: Float64 = -120.0
    if plan.measure_lufs:
        lufs = _compute_gated_lufs_ptr(blk_addr, block_cnt)
    return AudioMetrics(peak_lin, peak_db, rms_db, lufs, num_frames, PHX_AUD_OK)


struct RealtimeLoudnessMeter(Copyable, Movable, TrivialRegisterPassable):
    """Zero-heap streaming ITU-R BS.1770-4 loudness meter (Momentary 400ms, Short-Term 3s, Integrated)."""

    var sample_rate: Int
    var hop_frames: Int
    var k1: BiquadCoeffs
    var k2: BiquadCoeffs
    var kw1_z1: SIMD[DType.float64, 2]
    var kw1_z2: SIMD[DType.float64, 2]
    var kw2_z1: SIMD[DType.float64, 2]
    var kw2_z2: SIMD[DType.float64, 2]
    var sub_acc: Float64
    var sub_cnt: Int
    var ring_30: StaticTuple[Float64, 30]  # 30 x 100ms = 3.0s Short-Term window
    var ring_pos: Int
    var total_blocks: Int
    var momentary_lufs: Float64
    var short_term_lufs: Float64
    var int_sum: Float64
    var int_cnt: Int
    var integrated_lufs: Float64

    def __init__(out self, sample_rate: Int = 48000):
        var sr = sample_rate if sample_rate > 0 else 48000
        self.sample_rate = sr
        self.hop_frames = sr // 10 if sr >= 10 else 1
        self.k1 = BiquadCoeffs.k_weight_shelf(Float64(sr))
        self.k2 = BiquadCoeffs.k_weight_highpass(Float64(sr))
        self.kw1_z1 = SIMD[DType.float64, 2](0.0)
        self.kw1_z2 = SIMD[DType.float64, 2](0.0)
        self.kw2_z1 = SIMD[DType.float64, 2](0.0)
        self.kw2_z2 = SIMD[DType.float64, 2](0.0)
        self.sub_acc = 0.0
        self.sub_cnt = 0
        self.ring_30 = StaticTuple[Float64, 30](fill=0.0)
        self.ring_pos = 0
        self.total_blocks = 0
        self.momentary_lufs = -120.0
        self.short_term_lufs = -120.0
        self.int_sum = 0.0
        self.int_cnt = 0
        self.integrated_lufs = -120.0

    def reset(mut self):
        self.kw1_z1 = SIMD[DType.float64, 2](0.0)
        self.kw1_z2 = SIMD[DType.float64, 2](0.0)
        self.kw2_z1 = SIMD[DType.float64, 2](0.0)
        self.kw2_z2 = SIMD[DType.float64, 2](0.0)
        self.sub_acc = 0.0
        self.sub_cnt = 0
        self.ring_30 = StaticTuple[Float64, 30](fill=0.0)
        self.ring_pos = 0
        self.total_blocks = 0
        self.momentary_lufs = -120.0
        self.short_term_lufs = -120.0
        self.int_sum = 0.0
        self.int_cnt = 0
        self.integrated_lufs = -120.0

    def feed_planar_stereo(mut self, left_addr: Int, right_addr: Int, num_frames: Int):
        var lp = Pointer[Float32, ImmutAnyOrigin](unsafe_from_address=left_addr)
        var rp = Pointer[Float32, ImmutAnyOrigin](unsafe_from_address=right_addr)
        var k1 = self.k1
        var k2 = self.k2
        var z1_1 = self.kw1_z1
        var z2_1 = self.kw1_z2
        var z1_2 = self.kw2_z1
        var z2_2 = self.kw2_z2
        var hop = self.hop_frames
        var inv_hop = 1.0 / Float64(hop)
        var abs_thresh = pow(10.0, (-70.0 + 0.691) / 10.0)

        for i in range(num_frames):
            var s = SIMD[DType.float64, 2](Float64(lp[unsafe_offset=i]), Float64(rp[unsafe_offset=i]))
            var y1 = s * k1.b0 + z1_1
            z1_1 = s * k1.b1 - y1 * k1.a1 + z2_1
            z2_1 = s * k1.b2 - y1 * k1.a2
            var y2 = y1 * k2.b0 + z1_2
            z1_2 = y1 * k2.b1 - y2 * k2.a1 + z2_2
            z2_2 = y1 * k2.b2 - y2 * k2.a2
            var sq = y2 * y2
            self.sub_acc += sq[0] + sq[1]
            self.sub_cnt += 1
            if self.sub_cnt >= hop:
                var blk_ms = self.sub_acc * inv_hop
                self.ring_30[self.ring_pos] = blk_ms
                self.ring_pos = (self.ring_pos + 1) % 30
                self.total_blocks += 1
                self.sub_acc = 0.0
                self.sub_cnt = 0

                # Momentary = last 4 blocks (400 ms)
                var m_cnt = 4 if self.total_blocks >= 4 else self.total_blocks
                var m_sum: Float64 = 0.0
                for k in range(m_cnt):
                    var idx = (self.ring_pos + 30 - 1 - k) % 30
                    m_sum += self.ring_30[idx]
                var m_pow = m_sum / Float64(m_cnt)
                self.momentary_lufs = (-0.691 + 10.0 * log10(m_pow)) if m_pow > 1e-12 else -120.0

                # Short-Term = last 30 blocks (3 s)
                var st_cnt = 30 if self.total_blocks >= 30 else self.total_blocks
                var st_sum: Float64 = 0.0
                for k in range(st_cnt):
                    var idx = (self.ring_pos + 30 - 1 - k) % 30
                    st_sum += self.ring_30[idx]
                var st_pow = st_sum / Float64(st_cnt)
                self.short_term_lufs = (-0.691 + 10.0 * log10(st_pow)) if st_pow > 1e-12 else -120.0

                # Online BS.1770-4 absolute-gated integrated running average
                if self.total_blocks >= 4 and m_pow > abs_thresh:
                    self.int_sum += m_pow
                    self.int_cnt += 1
                    self.integrated_lufs = -0.691 + 10.0 * log10(self.int_sum / Float64(self.int_cnt))

        self.kw1_z1 = SIMD[DType.float64, 2](sanitize_f64_scalar(z1_1[0]), sanitize_f64_scalar(z1_1[1]))
        self.kw1_z2 = SIMD[DType.float64, 2](sanitize_f64_scalar(z2_1[0]), sanitize_f64_scalar(z2_1[1]))
        self.kw2_z1 = SIMD[DType.float64, 2](sanitize_f64_scalar(z1_2[0]), sanitize_f64_scalar(z1_2[1]))
        self.kw2_z2 = SIMD[DType.float64, 2](sanitize_f64_scalar(z2_2[0]), sanitize_f64_scalar(z2_2[1]))
