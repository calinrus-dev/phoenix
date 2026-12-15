"""Freestanding Zero-Heap 8/16-Line Feedback Delay Network (FDN) Reverb (AudioArena-backed).

Features:
  - 8 or 16 mutually prime delay lines with subtle sine-LFO chorus modulation (zero metallic ringing)
  - Orthogonal normalized Hadamard diffusion matrix (`O(N log N)` butterfly, strictly energy-preserving)
  - Independent low-frequency and high-frequency RT60 damping shelves per line (couples directly to
    Phase C `AcousticEnvProbe` ray-traced room acoustics!)
"""

from std.math import cos, exp, log, pow, sin
from std.utils import StaticTuple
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

comptime FDN_MAX_LINES: Int = 16
comptime FDN_TWO_PI: Float64 = 6.28318530717958647692
comptime FDN_LN_1000: Float64 = 6.90775527898213705205  # ln(1000) for -60 dB RT60 decay


@always_inline
def _prime_delay_48k(idx: Int) -> Int:
    """16 mutually prime delay lengths (samples @ 48 kHz, ~25 ms .. 97 ms) for dense modal spread."""
    if idx == 0: return 1187
    if idx == 1: return 1327
    if idx == 2: return 1493
    if idx == 3: return 1669
    if idx == 4: return 1871
    if idx == 5: return 2089
    if idx == 6: return 2333
    if idx == 7: return 2593
    if idx == 8: return 2857
    if idx == 9: return 3163
    if idx == 10: return 3491
    if idx == 11: return 3823
    if idx == 12: return 4099
    if idx == 13: return 4391
    if idx == 14: return 4657
    return 4933


struct FdnReverb(Copyable, Movable, TrivialRegisterPassable):
    """Zero-heap 8-line or 16-line Hadamard FDN Reverb with independent low/mid/high RT60 damping."""

    var sample_rate: Float64
    var num_lines: Int  # 8 or 16
    var line_cap: Int   # power of 2 per delay line
    var line_mask: Int
    var buf_addr: Int   # [num_lines * line_cap] Float32
    var write_pos: StaticTuple[Int, FDN_MAX_LINES]
    var base_delays: StaticTuple[Float64, FDN_MAX_LINES]
    var gain_low: StaticTuple[Float64, FDN_MAX_LINES]
    var gain_high: StaticTuple[Float64, FDN_MAX_LINES]
    var lp_coeff: Float64
    var lp_state: StaticTuple[Float64, FDN_MAX_LINES]
    var mod_phase: StaticTuple[Float64, FDN_MAX_LINES]
    var mod_inc: StaticTuple[Float64, FDN_MAX_LINES]
    var mod_depth_samples: Float64
    var rt60_low: Float64
    var rt60_mid: Float64
    var rt60_high: Float64
    var wet_mix: Float64
    var dry_mix: Float64

    def __init__(out self):
        self.sample_rate = 48000.0
        self.num_lines = 8
        self.line_cap = 0
        self.line_mask = 0
        self.buf_addr = 0
        self.write_pos = StaticTuple[Int, FDN_MAX_LINES](fill=0)
        self.base_delays = StaticTuple[Float64, FDN_MAX_LINES](fill=1200.0)
        self.gain_low = StaticTuple[Float64, FDN_MAX_LINES](fill=0.7)
        self.gain_high = StaticTuple[Float64, FDN_MAX_LINES](fill=0.5)
        self.lp_coeff = 0.5
        self.lp_state = StaticTuple[Float64, FDN_MAX_LINES](fill=0.0)
        self.mod_phase = StaticTuple[Float64, FDN_MAX_LINES](fill=0.0)
        self.mod_inc = StaticTuple[Float64, FDN_MAX_LINES](fill=0.0)
        self.mod_depth_samples = 6.0
        self.rt60_low = 1.8
        self.rt60_mid = 1.5
        self.rt60_high = 0.9
        self.wet_mix = 0.35
        self.dry_mix = 0.65

    @staticmethod
    def _calc_line_cap(sample_rate: Int) -> Int:
        var max_d = (5000 * sample_rate) // 48000 + 64
        var cap = 256
        while cap < max_d:
            cap <<= 1
        return cap

    @staticmethod
    def required_bytes(sample_rate: Int = 48000, num_lines: Int = 8) -> Int:
        if sample_rate <= 0 or (num_lines != 8 and num_lines != 16):
            return 0
        var cap = FdnReverb._calc_line_cap(sample_rate)
        return align_up(num_lines * cap * 4, AUDIO_ALIGN) + AUDIO_ALIGN

    def init_in_arena(
        mut self,
        mut arena: AudioArena,
        sample_rate: Int = 48000,
        num_lines: Int = 8,
        rt60_low: Float64 = 1.8,
        rt60_mid: Float64 = 1.5,
        rt60_high: Float64 = 0.9,
        wet_mix: Float64 = 0.35,
    ) -> Int32:
        if sample_rate <= 0 or (num_lines != 8 and num_lines != 16):
            return PHX_AUD_ERR_INVALID
        var cap = FdnReverb._calc_line_cap(sample_rate)
        var addr = arena.alloc_f32(num_lines * cap, True)
        if addr == 0:
            return PHX_AUD_ERR_OOM

        self.sample_rate = Float64(sample_rate)
        self.num_lines = num_lines
        self.line_cap = cap
        self.line_mask = cap - 1
        self.buf_addr = addr
        self.write_pos = StaticTuple[Int, FDN_MAX_LINES](fill=0)
        self.lp_state = StaticTuple[Float64, FDN_MAX_LINES](fill=0.0)
        self.mod_depth_samples = Float64(sample_rate) * 0.00018  # ~0.18 ms subtle chorus modulation

        var sr_scale = Float64(sample_rate) / 48000.0
        for i in range(num_lines):
            var d = Float64(_prime_delay_48k(i)) * sr_scale
            if d < 32.0:
                d = 32.0
            if d > Float64(cap - 32):
                d = Float64(cap - 32)
            self.base_delays[i] = d
            self.mod_phase[i] = FDN_TWO_PI * Float64(i) / Float64(num_lines)
            var rate_hz = 0.35 + Float64(i) * 0.07
            self.mod_inc[i] = FDN_TWO_PI * rate_hz / self.sample_rate

        self.set_rt60(rt60_low, rt60_mid, rt60_high, 2800.0)
        self.set_mix(wet_mix)
        return PHX_AUD_OK

    def set_mix(mut self, wet_mix: Float64):
        var w = wet_mix
        if w < 0.0:
            w = 0.0
        elif w > 1.0:
            w = 1.0
        self.wet_mix = w
        self.dry_mix = 1.0 - w

    def set_rt60(
        mut self,
        rt60_low: Float64,
        rt60_mid: Float64,
        rt60_high: Float64,
        crossover_hz: Float64 = 2800.0,
    ):
        """Updates per-line frequency-dependent feedback gains from physical RT60 targets (seconds)."""
        self.rt60_low = rt60_low if rt60_low >= 0.05 else 0.05
        self.rt60_mid = rt60_mid if rt60_mid >= 0.05 else 0.05
        self.rt60_high = rt60_high if rt60_high >= 0.05 else 0.05
        var fc = crossover_hz
        if fc < 200.0:
            fc = 200.0
        elif fc > 0.4 * self.sample_rate:
            fc = 0.4 * self.sample_rate
        self.lp_coeff = exp(-FDN_TWO_PI * fc / self.sample_rate)

        var rt_lo_eff = 0.5 * (self.rt60_low + self.rt60_mid)
        for i in range(self.num_lines):
            var tau = self.base_delays[i] / self.sample_rate
            var gl = exp(-FDN_LN_1000 * tau / rt_lo_eff)
            var gh = exp(-FDN_LN_1000 * tau / self.rt60_high)
            if gl > 0.995:
                gl = 0.995
            if gh > 0.995:
                gh = 0.995
            self.gain_low[i] = gl
            self.gain_high[i] = gh

    def reset(mut self):
        self.write_pos = StaticTuple[Int, FDN_MAX_LINES](fill=0)
        self.lp_state = StaticTuple[Float64, FDN_MAX_LINES](fill=0.0)
        if self.buf_addr != 0:
            var p = Pointer[Float32, MutUntrackedOrigin](unsafe_from_address=self.buf_addr)
            var total = self.num_lines * self.line_cap
            for i in range(total):
                p[unsafe_offset=i] = Float32(0.0)

    @staticmethod
    @always_inline
    def _hadamard_mix(mut v: StaticTuple[Float64, FDN_MAX_LINES], n: Int):
        """Fast normalized Walsh-Hadamard orthogonal transform (`O(N log N)`, strictly unitary)."""
        var h = 1
        while h < n:
            var i = 0
            while i < n:
                for j in range(h):
                    var a = v[i + j]
                    var b = v[i + j + h]
                    v[i + j] = a + b
                    v[i + j + h] = a - b
                i += h * 2
            h <<= 1
        var norm: Float64 = 0.3535533905932738 if n == 8 else 0.25  # 1/sqrt(8) or 1/sqrt(16)
        for i in range(n):
            v[i] = v[i] * norm

    def process_planar_stereo(
        mut self, left_addr: Int, right_addr: Int, num_frames: Int
    ):
        """Processes stereo audio in-place through the 8/16-line Hadamard FDN Reverb (zero heap)."""
        if self.buf_addr == 0 or num_frames <= 0:
            return
        var lp = Pointer[Float32, MutUntrackedOrigin](unsafe_from_address=left_addr)
        var rp = Pointer[Float32, MutUntrackedOrigin](unsafe_from_address=right_addr)
        var buf = Pointer[Float32, MutUntrackedOrigin](unsafe_from_address=self.buf_addr)
        var n = self.num_lines
        var cap = self.line_cap
        var mask = self.line_mask
        var lp_a = self.lp_coeff
        var one_m_lp = 1.0 - lp_a
        var inv_in = 1.0 / (2.8284271247461903 if n == 8 else 4.0)
        var out_scale = 0.5 if n == 8 else 0.3535533905932738
        var dry = self.dry_mix
        var wet = self.wet_mix
        var y_vec = StaticTuple[Float64, FDN_MAX_LINES](fill=0.0)

        for f in range(num_frames):
            var in_l = Float64(lp[unsafe_offset=f])
            var in_r = Float64(rp[unsafe_offset=f])
            var wet_l: Float64 = 0.0
            var wet_r: Float64 = 0.0

            # 1. Read fractional modulated tap + apply 1-pole low/high shelf damping per line
            for k in range(n):
                var ph = self.mod_phase[k] + self.mod_inc[k]
                if ph >= FDN_TWO_PI:
                    ph -= FDN_TWO_PI
                self.mod_phase[k] = ph
                var d = self.base_delays[k] + self.mod_depth_samples * sin(ph)
                var di = Int(d)
                var frac = d - Float64(di)
                var wp = self.write_pos[k]
                var base = k * cap
                var r0 = (wp - di) & mask
                var r1 = (r0 - 1) & mask
                var s0 = Float64(buf[unsafe_offset=base + r0])
                var s1 = Float64(buf[unsafe_offset=base + r1])
                var tap = s0 + (s1 - s0) * frac

                # Split low/high band damping via 1-pole crossover
                var lo = sanitize_f64_scalar(tap * one_m_lp + self.lp_state[k] * lp_a)
                self.lp_state[k] = lo
                var hi = tap - lo
                var damped = lo * self.gain_low[k] + hi * self.gain_high[k]
                y_vec[k] = damped

                # Decorrelated stereo output tap signs
                var sign_l: Float64 = 1.0 if ((k & 1) == 0) else -1.0
                var sign_r: Float64 = 1.0 if ((k & 2) == 0) else -1.0
                wet_l += damped * sign_l
                wet_r += damped * sign_r

            # 2. Orthogonal Hadamard diffusion matrix
            FdnReverb._hadamard_mix(y_vec, n)

            # 3. Write diffused feedback + stereo input injection back into delay lines
            for k in range(n):
                var inj = (in_l if (k & 1) == 0 else in_r) * inv_in
                var wp = self.write_pos[k]
                buf[unsafe_offset=k * cap + wp] = sanitize_f32_scalar(Float32(y_vec[k] + inj))
                self.write_pos[k] = (wp + 1) & mask

            lp[unsafe_offset=f] = sanitize_f32_scalar(Float32(in_l * dry + wet_l * out_scale * wet))
            rp[unsafe_offset=f] = sanitize_f32_scalar(Float32(in_r * dry + wet_r * out_scale * wet))
