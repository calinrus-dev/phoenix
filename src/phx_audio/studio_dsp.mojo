"""Freestanding Zero-Heap Studio DSP Suite: Cytomic ZDF SVF, Sidechain VCA Dynamics, ADAA Saturator,
Fractional Hermite/Thiran Delay, and Stereo Chorus/Flanger.

Strictly zero-heap, zero-raises, zero-PAL, 0 NaN/Inf under extreme audio-rate modulation.
"""

from std.math import cos, exp, log, log10, pow, sin, sqrt, tan
from .arena import (
    AUDIO_ALIGN,
    AudioArena,
    PHX_AUD_ERR_INVALID,
    PHX_AUD_ERR_OOM,
    PHX_AUD_OK,
    align_up,
    sanitize_f32_scalar,
    sanitize_f64_scalar,
)

comptime DSP_PI: Float64 = 3.14159265358979323846
comptime DSP_TWO_PI: Float64 = 6.28318530717958647692
comptime LN2_F64: Float64 = 0.69314718055994530942

# Cytomic ZDF SVF modes
comptime SVF_LP: Int32 = 0
comptime SVF_HP: Int32 = 1
comptime SVF_BP: Int32 = 2
comptime SVF_NOTCH: Int32 = 3
comptime SVF_PEAK: Int32 = 4
comptime SVF_LOW_SHELF: Int32 = 5
comptime SVF_HIGH_SHELF: Int32 = 6

# VCA Dynamics modes
comptime DYN_COMPRESSOR: Int32 = 0
comptime DYN_LIMITER: Int32 = 1
comptime DYN_GATE: Int32 = 2

# Fractional delay interpolation modes
comptime DELAY_HERMITE: Int32 = 0
comptime DELAY_THIRAN: Int32 = 1


struct CytomicSvf(Copyable, Movable, TrivialRegisterPassable):
    """Andrew Simper's Trapezoidal Zero-Delay-Feedback State Variable Filter (Float64 stereo state).

    Unconditionally stable under audio-rate cutoff and Q modulation across all 7 filter responses.
    """

    var sample_rate: Float64
    var mode: Int32
    var a1: Float64
    var a2: Float64
    var a3: Float64
    var m0: Float64
    var m1: Float64
    var m2: Float64
    var ic1eq_l: Float64
    var ic2eq_l: Float64
    var ic1eq_r: Float64
    var ic2eq_r: Float64

    def __init__(
        out self,
        sample_rate: Float64 = 48000.0,
        mode: Int32 = SVF_LP,
        cutoff_hz: Float64 = 1000.0,
        q: Float64 = 0.70710678,
        gain_db: Float64 = 0.0,
    ):
        self.sample_rate = sample_rate if sample_rate > 100.0 else 48000.0
        self.mode = mode
        self.a1 = 0.0
        self.a2 = 0.0
        self.a3 = 0.0
        self.m0 = 1.0
        self.m1 = 0.0
        self.m2 = 0.0
        self.ic1eq_l = 0.0
        self.ic2eq_l = 0.0
        self.ic1eq_r = 0.0
        self.ic2eq_r = 0.0
        self.set_params(mode, cutoff_hz, q, gain_db)

    def reset(mut self):
        self.ic1eq_l = 0.0
        self.ic2eq_l = 0.0
        self.ic1eq_r = 0.0
        self.ic2eq_r = 0.0

    def set_params(
        mut self, mode: Int32, cutoff_hz: Float64, q: Float64 = 0.70710678, gain_db: Float64 = 0.0
    ):
        self.mode = mode
        var fc = cutoff_hz
        var max_fc = 0.48 * self.sample_rate
        if fc < 10.0:
            fc = 10.0
        elif fc > max_fc:
            fc = max_fc
        var qq = q
        if qq < 0.1:
            qq = 0.1
        elif qq > 30.0:
            qq = 30.0

        var g = tan(DSP_PI * fc / self.sample_rate)
        var k = 1.0 / qq

        if mode == SVF_LP:
            self.a1 = 1.0 / (1.0 + g * (g + k))
            self.a2 = g * self.a1
            self.a3 = g * self.a2
            self.m0 = 0.0
            self.m1 = 0.0
            self.m2 = 1.0
        elif mode == SVF_HP:
            self.a1 = 1.0 / (1.0 + g * (g + k))
            self.a2 = g * self.a1
            self.a3 = g * self.a2
            self.m0 = 1.0
            self.m1 = -k
            self.m2 = -1.0
        elif mode == SVF_BP:
            self.a1 = 1.0 / (1.0 + g * (g + k))
            self.a2 = g * self.a1
            self.a3 = g * self.a2
            self.m0 = 0.0
            self.m1 = 1.0
            self.m2 = 0.0
        elif mode == SVF_NOTCH:
            self.a1 = 1.0 / (1.0 + g * (g + k))
            self.a2 = g * self.a1
            self.a3 = g * self.a2
            self.m0 = 1.0
            self.m1 = -k
            self.m2 = 0.0
        elif mode == SVF_PEAK:
            var A = pow(10.0, gain_db / 40.0)
            var kk = 1.0 / (qq * A)
            self.a1 = 1.0 / (1.0 + g * (g + kk))
            self.a2 = g * self.a1
            self.a3 = g * self.a2
            self.m0 = 1.0
            self.m1 = kk * (A * A - 1.0)
            self.m2 = 0.0
        elif mode == SVF_LOW_SHELF:
            var A = pow(10.0, gain_db / 40.0)
            var gs = g / sqrt(A)
            self.a1 = 1.0 / (1.0 + gs * (gs + k))
            self.a2 = gs * self.a1
            self.a3 = gs * self.a2
            self.m0 = 1.0
            self.m1 = k * (A - 1.0)
            self.m2 = A * A - 1.0
        else:  # SVF_HIGH_SHELF
            var A = pow(10.0, gain_db / 40.0)
            var gs = g * sqrt(A)
            self.a1 = 1.0 / (1.0 + gs * (gs + k))
            self.a2 = gs * self.a1
            self.a3 = gs * self.a2
            self.m0 = A * A
            self.m1 = k * (1.0 - A) * A
            self.m2 = 1.0 - A * A

    @always_inline
    def process_sample_mono(mut self, v0: Float64) -> Float64:
        var v3 = v0 - self.ic2eq_l
        var v1 = self.a1 * self.ic1eq_l + self.a2 * v3
        var v2 = self.ic2eq_l + self.a2 * self.ic1eq_l + self.a3 * v3
        self.ic1eq_l = sanitize_f64_scalar(2.0 * v1 - self.ic1eq_l)
        self.ic2eq_l = sanitize_f64_scalar(2.0 * v2 - self.ic2eq_l)
        return self.m0 * v0 + self.m1 * v1 + self.m2 * v2

    def process_planar_stereo(
        mut self, left_addr: Int, right_addr: Int, num_frames: Int
    ):
        var lp = Pointer[Float32, MutUntrackedOrigin](unsafe_from_address=left_addr)
        var rp = Pointer[Float32, MutUntrackedOrigin](unsafe_from_address=right_addr)
        var a1 = self.a1
        var a2 = self.a2
        var a3 = self.a3
        var m0 = self.m0
        var m1 = self.m1
        var m2 = self.m2
        var c1 = SIMD[DType.float64, 2](self.ic1eq_l, self.ic1eq_r)
        var c2 = SIMD[DType.float64, 2](self.ic2eq_l, self.ic2eq_r)

        for i in range(num_frames):
            var v0 = SIMD[DType.float64, 2](Float64(lp[unsafe_offset=i]), Float64(rp[unsafe_offset=i]))
            var v3 = v0 - c2
            var v1 = c1 * a1 + v3 * a2
            var v2 = c2 + c1 * a2 + v3 * a3
            c1 = v1 * 2.0 - c1
            c2 = v2 * 2.0 - c2
            var y = v0 * m0 + v1 * m1 + v2 * m2
            lp[unsafe_offset=i] = sanitize_f32_scalar(Float32(y[0]))
            rp[unsafe_offset=i] = sanitize_f32_scalar(Float32(y[1]))

        self.ic1eq_l = sanitize_f64_scalar(c1[0])
        self.ic1eq_r = sanitize_f64_scalar(c1[1])
        self.ic2eq_l = sanitize_f64_scalar(c2[0])
        self.ic2eq_r = sanitize_f64_scalar(c2[1])


struct VcaDynamics(Copyable, Movable, TrivialRegisterPassable):
    """Studio stereo-linked VCA Compressor / Limiter / Gate with soft knee & external sidechain."""

    var sample_rate: Float64
    var mode: Int32
    var threshold_db: Float64
    var ratio: Float64
    var knee_db: Float64
    var makeup_lin: Float64
    var range_db: Float64  # max gate attenuation (e.g. -60 dB)
    var attack_coeff: Float64
    var release_coeff: Float64
    var env_db: Float64
    var last_gr_db: Float64

    def __init__(
        out self,
        sample_rate: Float64 = 48000.0,
        mode: Int32 = DYN_COMPRESSOR,
        threshold_db: Float64 = -18.0,
        ratio: Float64 = 4.0,
        knee_db: Float64 = 6.0,
        attack_ms: Float64 = 10.0,
        release_ms: Float64 = 100.0,
        makeup_db: Float64 = 0.0,
    ):
        var sr = sample_rate if sample_rate > 100.0 else 48000.0
        self.sample_rate = sr
        self.mode = mode
        self.threshold_db = threshold_db
        self.ratio = ratio if ratio >= 1.0 else 1.0
        if mode == DYN_LIMITER:
            self.ratio = 100.0
        self.knee_db = knee_db if knee_db >= 0.0 else 0.0
        self.makeup_lin = pow(10.0, makeup_db / 20.0)
        self.range_db = -60.0
        var att = attack_ms if attack_ms >= 0.1 else 0.1
        var rel = release_ms if release_ms >= 5.0 else 5.0
        self.attack_coeff = exp(-1.0 / (sr * att * 0.001))
        self.release_coeff = exp(-1.0 / (sr * rel * 0.001))
        self.env_db = -120.0
        self.last_gr_db = 0.0

    def reset(mut self):
        self.env_db = -120.0
        self.last_gr_db = 0.0

    @always_inline
    def _compute_gain_db(self, level_db: Float64) -> Float64:
        var t = self.threshold_db
        var w = self.knee_db
        var half_w = 0.5 * w
        if self.mode == DYN_GATE:
            if level_db >= t + half_w:
                return 0.0
            elif w > 0.001 and level_db > t - half_w:
                var d = (t + half_w - level_db)
                var gr = -(self.ratio - 1.0) * d * d / (2.0 * w)
                return gr if gr > self.range_db else self.range_db
            else:
                var gr = (level_db - t) * (self.ratio - 1.0)
                return gr if gr > self.range_db else self.range_db
        else:
            var slope = (1.0 / self.ratio) - 1.0
            if level_db <= t - half_w:
                return 0.0
            elif w > 0.001 and level_db < t + half_w:
                var d = level_db - t + half_w
                return slope * d * d / (2.0 * w)
            else:
                return slope * (level_db - t)

    def process_planar_stereo(
        mut self,
        left_addr: Int,
        right_addr: Int,
        num_frames: Int,
        sidechain_l_addr: Int = 0,
        sidechain_r_addr: Int = 0,
    ):
        """Processes planar stereo audio in-place; uses external sidechain if non-zero."""
        var lp = Pointer[Float32, MutUntrackedOrigin](unsafe_from_address=left_addr)
        var rp = Pointer[Float32, MutUntrackedOrigin](unsafe_from_address=right_addr)
        var sc_l = Pointer[Float32, ImmutAnyOrigin](
            unsafe_from_address=sidechain_l_addr if sidechain_l_addr != 0 else left_addr
        )
        var sc_r = Pointer[Float32, ImmutAnyOrigin](
            unsafe_from_address=sidechain_r_addr if sidechain_r_addr != 0 else right_addr
        )
        var att = self.attack_coeff
        var rel = self.release_coeff
        var env = self.env_db
        var makeup = self.makeup_lin
        var gr_out: Float64 = 0.0

        for i in range(num_frames):
            var sl = Float64(sc_l[unsafe_offset=i])
            var sr = Float64(sc_r[unsafe_offset=i])
            var al = -sl if sl < 0.0 else sl
            var ar = -sr if sr < 0.0 else sr
            var det = al if al > ar else ar
            var det_db = 20.0 * log10(det) if det > 1e-6 else -120.0

            if det_db > env:
                env = det_db + att * (env - det_db)
            else:
                env = det_db + rel * (env - det_db)

            var gr_db = self._compute_gain_db(env)
            gr_out = gr_db
            var gain = pow(10.0, gr_db / 20.0) * makeup
            lp[unsafe_offset=i] = sanitize_f32_scalar(Float32(Float64(lp[unsafe_offset=i]) * gain))
            rp[unsafe_offset=i] = sanitize_f32_scalar(Float32(Float64(rp[unsafe_offset=i]) * gain))

        self.env_db = env
        self.last_gr_db = gr_out


@always_inline
def _tanh_f64(x: Float64) -> Float64:
    if x > 18.0:
        return 1.0
    if x < -18.0:
        return -1.0
    var e2x = exp(2.0 * x)
    return (e2x - 1.0) / (e2x + 1.0)


@always_inline
def _tanh_ad1(x: Float64) -> Float64:
    """Exact 1st antiderivative F1(x) = ln(cosh(x)), overflow-safe for all real x."""
    var ax = -x if x < 0.0 else x
    if ax > 20.0:
        return ax - LN2_F64
    return ax + log(1.0 + exp(-2.0 * ax)) - LN2_F64


struct AdaaSaturator(Copyable, Movable, TrivialRegisterPassable):
    """Analytic 1st-order Antiderivative Anti-Aliasing (ADAA) tanh waveshaper saturator.

    Substantially suppresses harmonic aliasing foldback vs naive `tanh(drive * x)` without needing
    heavy oversampling, using exact overflow-safe `F1(x) = ln(cosh(x))` with ill-conditioning guard.
    """

    var drive: Float64
    var output_gain: Float64
    var x_prev_l: Float64
    var f1_prev_l: Float64
    var x_prev_r: Float64
    var f1_prev_r: Float64

    def __init__(out self, drive: Float64 = 4.0, output_gain: Float64 = 1.0):
        self.drive = drive if drive >= 0.1 else 0.1
        self.output_gain = output_gain
        self.x_prev_l = 0.0
        self.f1_prev_l = 0.0
        self.x_prev_r = 0.0
        self.f1_prev_r = 0.0

    def reset(mut self):
        self.x_prev_l = 0.0
        self.f1_prev_l = 0.0
        self.x_prev_r = 0.0
        self.f1_prev_r = 0.0

    @always_inline
    def _adaa_step(self, x: Float64, x_prev: Float64, f1_prev: Float64, mut f1_out: Float64) -> Float64:
        f1_out = _tanh_ad1(x)
        var dx = x - x_prev
        var adx = -dx if dx < 0.0 else dx
        if adx < 1e-5:
            return _tanh_f64(0.5 * (x + x_prev))
        return (f1_out - f1_prev) / dx

    def process_planar_stereo(
        mut self, left_addr: Int, right_addr: Int, num_frames: Int
    ):
        var lp = Pointer[Float32, MutUntrackedOrigin](unsafe_from_address=left_addr)
        var rp = Pointer[Float32, MutUntrackedOrigin](unsafe_from_address=right_addr)
        var drv = self.drive
        var og = self.output_gain
        var xl = self.x_prev_l
        var fl = self.f1_prev_l
        var xr = self.x_prev_r
        var fr = self.f1_prev_r

        for i in range(num_frames):
            var nx_l = Float64(lp[unsafe_offset=i]) * drv
            var nf_l: Float64 = 0.0
            var yl = self._adaa_step(nx_l, xl, fl, nf_l)
            xl = nx_l
            fl = nf_l

            var nx_r = Float64(rp[unsafe_offset=i]) * drv
            var nf_r: Float64 = 0.0
            var yr = self._adaa_step(nx_r, xr, fr, nf_r)
            xr = nx_r
            fr = nf_r

            lp[unsafe_offset=i] = sanitize_f32_scalar(Float32(yl * og))
            rp[unsafe_offset=i] = sanitize_f32_scalar(Float32(yr * og))

        self.x_prev_l = xl
        self.f1_prev_l = fl
        self.x_prev_r = xr
        self.f1_prev_r = fr


struct FractionalStereoDelay(Copyable, Movable, TrivialRegisterPassable):
    """Zero-heap AudioArena stereo fractional delay line (4-pt Cubic Hermite or 1st-order Thiran AP)."""

    var sample_rate: Float64
    var buf_len: Int  # power of two
    var mask: Int
    var write_pos: Int
    var buf_l_addr: Int
    var buf_r_addr: Int
    var delay_l_samples: Float64
    var delay_r_samples: Float64
    var feedback: Float64
    var mix: Float64
    var damp: Float64
    var interp_mode: Int32
    var damp_l: Float64
    var damp_r: Float64
    var ap_prev_in_l: Float64
    var ap_prev_out_l: Float64
    var ap_prev_in_r: Float64
    var ap_prev_out_r: Float64

    def __init__(out self):
        self.sample_rate = 48000.0
        self.buf_len = 0
        self.mask = 0
        self.write_pos = 0
        self.buf_l_addr = 0
        self.buf_r_addr = 0
        self.delay_l_samples = 480.0
        self.delay_r_samples = 480.0
        self.feedback = 0.35
        self.mix = 0.5
        self.damp = 0.25
        self.interp_mode = DELAY_HERMITE
        self.damp_l = 0.0
        self.damp_r = 0.0
        self.ap_prev_in_l = 0.0
        self.ap_prev_out_l = 0.0
        self.ap_prev_in_r = 0.0
        self.ap_prev_out_r = 0.0

    @staticmethod
    def _pow2_cap(max_delay_samples: Int) -> Int:
        var n = 64
        var target = max_delay_samples + 16
        while n < target:
            n <<= 1
        return n

    @staticmethod
    def required_bytes(max_delay_samples: Int) -> Int:
        if max_delay_samples <= 0:
            return 0
        var cap = FractionalStereoDelay._pow2_cap(max_delay_samples)
        return align_up(cap * 4, AUDIO_ALIGN) * 2 + AUDIO_ALIGN

    def init_in_arena(
        mut self,
        mut arena: AudioArena,
        sample_rate: Float64,
        max_delay_samples: Int,
        interp_mode: Int32 = DELAY_HERMITE,
    ) -> Int32:
        if sample_rate <= 0.0 or max_delay_samples <= 0:
            return PHX_AUD_ERR_INVALID
        var cap = FractionalStereoDelay._pow2_cap(max_delay_samples)
        var la = arena.alloc_f32(cap, True)
        var ra = arena.alloc_f32(cap, True)
        if la == 0 or ra == 0:
            return PHX_AUD_ERR_OOM
        self.sample_rate = sample_rate
        self.buf_len = cap
        self.mask = cap - 1
        self.write_pos = 0
        self.buf_l_addr = la
        self.buf_r_addr = ra
        self.interp_mode = interp_mode
        return PHX_AUD_OK

    @always_inline
    def _read_hermite(
        self, ptr: Pointer[Float32, ImmutAnyOrigin], d_samples: Float64
    ) -> Float64:
        var d = d_samples
        var max_d = Float64(self.buf_len - 4)
        if d < 1.0:
            d = 1.0
        elif d > max_d:
            d = max_d
        var di = Int(d)
        var frac = d - Float64(di)
        var m = self.mask
        var i1 = (self.write_pos - di) & m
        var i0 = (i1 + 1) & m
        var i2 = (i1 - 1) & m
        var i3 = (i1 - 2) & m
        var y0 = Float64(ptr[unsafe_offset=i0])
        var y1 = Float64(ptr[unsafe_offset=i1])
        var y2 = Float64(ptr[unsafe_offset=i2])
        var y3 = Float64(ptr[unsafe_offset=i3])
        var c0 = y1
        var c1 = 0.5 * (y2 - y0)
        var c2 = y0 - 2.5 * y1 + 2.0 * y2 - 0.5 * y3
        var c3 = 0.5 * (y3 - y0) + 1.5 * (y1 - y2)
        return ((c3 * frac + c2) * frac + c1) * frac + c0

    @always_inline
    def _read_thiran(
        self,
        ptr: Pointer[Float32, ImmutAnyOrigin],
        d_samples: Float64,
        mut prev_in: Float64,
        mut prev_out: Float64,
    ) -> Float64:
        var d = d_samples
        var max_d = Float64(self.buf_len - 4)
        if d < 1.5:
            d = 1.5
        elif d > max_d:
            d = max_d
        var di = Int(d - 0.5)
        var frac = d - Float64(di)
        var eta = (1.0 - frac) / (1.0 + frac)
        var x = Float64(ptr[unsafe_offset=(self.write_pos - di) & self.mask])
        var y = eta * (x - prev_out) + prev_in
        prev_in = x
        prev_out = sanitize_f64_scalar(y)
        return y

    def process_planar_stereo(
        mut self, left_addr: Int, right_addr: Int, num_frames: Int
    ):
        if self.buf_len <= 0:
            return
        var lp = Pointer[Float32, MutUntrackedOrigin](unsafe_from_address=left_addr)
        var rp = Pointer[Float32, MutUntrackedOrigin](unsafe_from_address=right_addr)
        var bl_r = Pointer[Float32, ImmutAnyOrigin](unsafe_from_address=self.buf_l_addr)
        var br_r = Pointer[Float32, ImmutAnyOrigin](unsafe_from_address=self.buf_r_addr)
        var bl_w = Pointer[Float32, MutUntrackedOrigin](unsafe_from_address=self.buf_l_addr)
        var br_w = Pointer[Float32, MutUntrackedOrigin](unsafe_from_address=self.buf_r_addr)
        var fb = self.feedback
        if fb > 0.98:
            fb = 0.98
        elif fb < -0.98:
            fb = -0.98
        var dry = 1.0 - self.mix
        var wet = self.mix
        var dm = self.damp

        for i in range(num_frames):
            var xl = Float64(lp[unsafe_offset=i])
            var xr = Float64(rp[unsafe_offset=i])
            var dl: Float64
            var dr: Float64
            if self.interp_mode == DELAY_THIRAN:
                dl = self._read_thiran(bl_r, self.delay_l_samples, self.ap_prev_in_l, self.ap_prev_out_l)
                dr = self._read_thiran(br_r, self.delay_r_samples, self.ap_prev_in_r, self.ap_prev_out_r)
            else:
                dl = self._read_hermite(bl_r, self.delay_l_samples)
                dr = self._read_hermite(br_r, self.delay_r_samples)

            self.damp_l = sanitize_f64_scalar(dl * (1.0 - dm) + self.damp_l * dm)
            self.damp_r = sanitize_f64_scalar(dr * (1.0 - dm) + self.damp_r * dm)
            bl_w[unsafe_offset=self.write_pos] = sanitize_f32_scalar(Float32(xl + self.damp_l * fb))
            br_w[unsafe_offset=self.write_pos] = sanitize_f32_scalar(Float32(xr + self.damp_r * fb))
            self.write_pos = (self.write_pos + 1) & self.mask

            lp[unsafe_offset=i] = sanitize_f32_scalar(Float32(xl * dry + dl * wet))
            rp[unsafe_offset=i] = sanitize_f32_scalar(Float32(xr * dry + dr * wet))


struct StereoChorusFlanger(Copyable, Movable, TrivialRegisterPassable):
    """Zero-heap quadrature LFO Stereo Chorus / Flanger built over `FractionalStereoDelay`."""

    var delay: FractionalStereoDelay
    var rate_hz: Float64
    var base_delay_ms: Float64
    var depth_ms: Float64
    var lfo_phase: Float64

    def __init__(out self):
        self.delay = FractionalStereoDelay()
        self.rate_hz = 0.6
        self.base_delay_ms = 12.0
        self.depth_ms = 4.0
        self.lfo_phase = 0.0

    @staticmethod
    def required_bytes(sample_rate: Int) -> Int:
        var max_samp = (sample_rate * 60) // 1000 + 64
        return FractionalStereoDelay.required_bytes(max_samp)

    def init_in_arena(
        mut self,
        mut arena: AudioArena,
        sample_rate: Float64,
        rate_hz: Float64 = 0.6,
        base_delay_ms: Float64 = 12.0,
        depth_ms: Float64 = 4.0,
        feedback: Float64 = 0.2,
        mix: Float64 = 0.45,
    ) -> Int32:
        var max_samp = Int(sample_rate * 0.060) + 64
        var rc = self.delay.init_in_arena(arena, sample_rate, max_samp, DELAY_HERMITE)
        if rc != PHX_AUD_OK:
            return rc
        self.rate_hz = rate_hz
        self.base_delay_ms = base_delay_ms
        self.depth_ms = depth_ms
        self.delay.feedback = feedback
        self.delay.mix = mix
        self.delay.damp = 0.15
        self.lfo_phase = 0.0
        return PHX_AUD_OK

    def process_planar_stereo(
        mut self, left_addr: Int, right_addr: Int, num_frames: Int
    ):
        var sr = self.delay.sample_rate
        var d_phase = DSP_TWO_PI * self.rate_hz / sr
        var lp = Pointer[Float32, MutUntrackedOrigin](unsafe_from_address=left_addr)
        var rp = Pointer[Float32, MutUntrackedOrigin](unsafe_from_address=right_addr)
        var bl_r = Pointer[Float32, ImmutAnyOrigin](unsafe_from_address=self.delay.buf_l_addr)
        var br_r = Pointer[Float32, ImmutAnyOrigin](unsafe_from_address=self.delay.buf_r_addr)
        var bl_w = Pointer[Float32, MutUntrackedOrigin](unsafe_from_address=self.delay.buf_l_addr)
        var br_w = Pointer[Float32, MutUntrackedOrigin](unsafe_from_address=self.delay.buf_r_addr)
        var base_s = self.base_delay_ms * 0.001 * sr
        var dep_s = self.depth_ms * 0.001 * sr
        var fb = self.delay.feedback
        var dry = 1.0 - self.delay.mix
        var wet = self.delay.mix

        for i in range(num_frames):
            var lfo_l = sin(self.lfo_phase)
            var lfo_r = cos(self.lfo_phase)  # 90-degree quadrature stereo width
            self.lfo_phase += d_phase
            if self.lfo_phase >= DSP_TWO_PI:
                self.lfo_phase -= DSP_TWO_PI

            var dl = self.delay._read_hermite(bl_r, base_s + dep_s * lfo_l)
            var dr = self.delay._read_hermite(br_r, base_s + dep_s * lfo_r)
            var xl = Float64(lp[unsafe_offset=i])
            var xr = Float64(rp[unsafe_offset=i])
            bl_w[unsafe_offset=self.delay.write_pos] = sanitize_f32_scalar(Float32(xl + dl * fb))
            br_w[unsafe_offset=self.delay.write_pos] = sanitize_f32_scalar(Float32(xr + dr * fb))
            self.delay.write_pos = (self.delay.write_pos + 1) & self.delay.mask
            lp[unsafe_offset=i] = sanitize_f32_scalar(Float32(xl * dry + dl * wet))
            rp[unsafe_offset=i] = sanitize_f32_scalar(Float32(xr * dry + dr * wet))
