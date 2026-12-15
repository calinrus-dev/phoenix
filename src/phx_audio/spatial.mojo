"""Freestanding real-time spatial audio primitives: Constant-Power Panner & Distance/Occlusion LPF."""

from std.math import cos, exp, pow, sin
from .biquad import BiquadCoeffs

comptime QUARTER_PI: Float64 = 0.78539816339744830962


struct ConstantPowerPanner(Copyable, Movable):
    """Constant-power stereo panner (`L^2 + R^2 == 1.0`) with zipper-free parameter smoothing.

    Zero heap allocations per `process_*` call — suitable for real-time audio engine buses.
    """

    var sample_rate: Int
    var pan: Float64  # [-1.0 (hard left) .. 0.0 (center) .. +1.0 (hard right)]
    var gain: Float64
    var cur_l: Float64
    var cur_r: Float64
    var target_l: Float64
    var target_r: Float64
    var smooth_coeff: Float64

    def __init__(
        out self,
        sample_rate: Int,
        pan: Float64 = 0.0,
        gain: Float64 = 1.0,
        smooth_ms: Float64 = 5.0,
    ) raises:
        if sample_rate <= 0:
            raise Error("ConstantPowerPanner requires positive sample_rate")
        self.sample_rate = sample_rate
        self.pan = 0.0
        self.gain = gain
        self.cur_l = 0.7071067811865476 * gain
        self.cur_r = 0.7071067811865476 * gain
        self.target_l = self.cur_l
        self.target_r = self.cur_r
        var sm = smooth_ms if smooth_ms >= 0.0 else 0.0
        self.smooth_coeff = exp(-1.0 / (Float64(sample_rate) * sm * 0.001)) if sm > 0.01 else 0.0
        self.set_pan_gain(pan, gain, snap=True)

    def set_pan_gain(mut self, pan: Float64, gain: Float64 = 1.0, snap: Bool = False):
        var p = pan
        if p < -1.0:
            p = -1.0
        elif p > 1.0:
            p = 1.0
        self.pan = p
        self.gain = gain if gain >= 0.0 else 0.0
        var theta = (p + 1.0) * QUARTER_PI
        self.target_l = cos(theta) * self.gain
        self.target_r = sin(theta) * self.gain
        if snap:
            self.cur_l = self.target_l
            self.cur_r = self.target_r

    def process_mono_to_stereo(
        mut self, mono_src_addr: Int, stereo_dst_addr: Int, num_frames: Int
    ):
        """Pans a mono Float32 buffer into an interleaved stereo Float32 buffer (zero allocations)."""
        var src = Pointer[Float32, ImmutAnyOrigin](unsafe_from_address=mono_src_addr)
        var dst = Pointer[Float32, MutUntrackedOrigin](unsafe_from_address=stereo_dst_addr)
        var c = self.smooth_coeff
        var one_minus_c = 1.0 - c
        var gl = self.cur_l
        var gr = self.cur_r
        var tl = self.target_l
        var tr = self.target_r

        for i in range(num_frames):
            gl = gl * c + tl * one_minus_c
            gr = gr * c + tr * one_minus_c
            var s = Float64(src[unsafe_offset=i])
            dst[unsafe_offset=i * 2] = Float32(s * gl)
            dst[unsafe_offset=i * 2 + 1] = Float32(s * gr)

        self.cur_l = gl
        self.cur_r = gr

    def process_stereo_inplace(mut self, stereo_addr: Int, num_frames: Int):
        """Applies constant-power balance/panning to interleaved stereo Float32 audio in-place."""
        var buf = Pointer[Float32, MutUntrackedOrigin](unsafe_from_address=stereo_addr)
        var c = self.smooth_coeff
        var one_minus_c = 1.0 - c
        var gl = self.cur_l
        var gr = self.cur_r
        var tl = self.target_l
        var tr = self.target_r
        comptime SQRT2: Float64 = 1.4142135623730951

        for i in range(num_frames):
            gl = gl * c + tl * one_minus_c
            gr = gr * c + tr * one_minus_c
            var off = i * 2
            var l = Float64(buf[unsafe_offset=off])
            var r = Float64(buf[unsafe_offset=off + 1])
            buf[unsafe_offset=off] = Float32(l * gl * SQRT2)
            buf[unsafe_offset=off + 1] = Float32(r * gr * SQRT2)

        self.cur_l = gl
        self.cur_r = gr


struct DistanceOcclusionFilter(Copyable, Movable):
    """Real-time Float64 low-pass occlusion + distance attenuation filter (zero allocations per block).

    Maps normalized `occlusion` [0..1] and `distance` (>= 0) into smooth inverse-distance rolloff
    and logarithmic low-pass cutoff modulation (`max_cutoff_hz -> min_cutoff_hz`).
    """

    var sample_rate: Int
    var ref_distance: Float64
    var max_distance: Float64
    var rolloff: Float64
    var min_cutoff_hz: Float64
    var max_cutoff_hz: Float64
    var target_gain: Float64
    var cur_gain: Float64
    var gain_smooth: Float64
    var cutoff_hz: Float64
    var coeffs: BiquadCoeffs
    var z1_l: Float64
    var z2_l: Float64
    var z1_r: Float64
    var z2_r: Float64

    def __init__(
        out self,
        sample_rate: Int,
        ref_distance: Float64 = 1.0,
        max_distance: Float64 = 50.0,
        rolloff: Float64 = 1.0,
        min_cutoff_hz: Float64 = 450.0,
        max_cutoff_hz: Float64 = 18000.0,
    ) raises:
        if sample_rate <= 0:
            raise Error("DistanceOcclusionFilter requires positive sample_rate")
        self.sample_rate = sample_rate
        self.ref_distance = ref_distance if ref_distance > 0.01 else 0.01
        self.max_distance = max_distance if max_distance > self.ref_distance else self.ref_distance + 1.0
        self.rolloff = rolloff if rolloff >= 0.0 else 0.0
        self.min_cutoff_hz = min_cutoff_hz if min_cutoff_hz >= 40.0 else 40.0
        var nyq = 0.45 * Float64(sample_rate)
        self.max_cutoff_hz = max_cutoff_hz if max_cutoff_hz < nyq else nyq
        self.target_gain = 1.0
        self.cur_gain = 1.0
        self.gain_smooth = exp(-1.0 / (Float64(sample_rate) * 0.008))
        self.cutoff_hz = self.max_cutoff_hz
        self.coeffs = BiquadCoeffs.low_pass(Float64(sample_rate), self.cutoff_hz)
        self.z1_l = 0.0
        self.z2_l = 0.0
        self.z1_r = 0.0
        self.z2_r = 0.0

    def reset(mut self):
        self.z1_l = 0.0
        self.z2_l = 0.0
        self.z1_r = 0.0
        self.z2_r = 0.0

    def set_distance_occlusion(
        mut self, distance: Float64, occlusion: Float64, snap: Bool = False
    ):
        """Updates inverse-distance attenuation + air-absorption/occlusion low-pass cutoff."""
        var d = distance
        if d < self.ref_distance:
            d = self.ref_distance
        elif d > self.max_distance:
            d = self.max_distance
        var occ = occlusion
        if occ < 0.0:
            occ = 0.0
        elif occ > 1.0:
            occ = 1.0

        # Inverse distance model + up to -12 dB direct occlusion attenuation.
        var dist_gain = self.ref_distance / (
            self.ref_distance + self.rolloff * (d - self.ref_distance)
        )
        var occ_gain = pow(10.0, -0.6 * occ)  # -12 dB at occlusion = 1.0
        self.target_gain = dist_gain * occ_gain
        if snap:
            self.cur_gain = self.target_gain

        # Combine air absorption (distance fraction) and obstacle occlusion into log-frequency cutoff.
        var dist_norm = (d - self.ref_distance) / (self.max_distance - self.ref_distance)
        var damp = occ * 0.80 + dist_norm * 0.25
        if damp > 1.0:
            damp = 1.0
        var ratio = self.min_cutoff_hz / self.max_cutoff_hz
        self.cutoff_hz = self.max_cutoff_hz * pow(ratio, damp)
        self.coeffs = BiquadCoeffs.low_pass(Float64(self.sample_rate), self.cutoff_hz)

    def process_mono_inplace(mut self, mono_addr: Int, num_frames: Int):
        var buf = Pointer[Float32, MutUntrackedOrigin](unsafe_from_address=mono_addr)
        var c = self.coeffs
        var g = self.cur_gain
        var tg = self.target_gain
        var sm = self.gain_smooth
        var one_m = 1.0 - sm
        var z1 = self.z1_l
        var z2 = self.z2_l

        for i in range(num_frames):
            g = g * sm + tg * one_m
            var x = Float64(buf[unsafe_offset=i]) * g
            var y = x * c.b0 + z1
            z1 = x * c.b1 - y * c.a1 + z2
            z2 = x * c.b2 - y * c.a2
            buf[unsafe_offset=i] = Float32(y)

        self.cur_gain = g
        self.z1_l = z1
        self.z2_l = z2

    def process_stereo_inplace(mut self, stereo_addr: Int, num_frames: Int):
        var buf = Pointer[Float32, MutUntrackedOrigin](unsafe_from_address=stereo_addr)
        var c = self.coeffs
        var g = self.cur_gain
        var tg = self.target_gain
        var sm = self.gain_smooth
        var one_m = 1.0 - sm
        var z1 = SIMD[DType.float64, 2](self.z1_l, self.z1_r)
        var z2 = SIMD[DType.float64, 2](self.z2_l, self.z2_r)

        for i in range(num_frames):
            g = g * sm + tg * one_m
            var off = i * 2
            var x = buf.unsafe_offset(off).unsafe_load[width=2]().cast[DType.float64]() * g
            var y = x * c.b0 + z1
            z1 = x * c.b1 - y * c.a1 + z2
            z2 = x * c.b2 - y * c.a2
            buf.unsafe_offset(off).unsafe_store(y.cast[DType.float32]())

        self.cur_gain = g
        self.z1_l = z1[0]
        self.z1_r = z1[1]
        self.z2_l = z2[0]
        self.z2_r = z2[1]
