"""Freestanding Zero-Heap Physical Modeling Synthesis: Digital Waveguides & SIMD Modal Synthesis.

Zero WAV sample banks required:
  - `WaveguideString`: Plucked & bowed string waveguide with fractional Thiran pitch tuning,
    2nd-order all-pass stiffness dispersion, loop damping, and stick-slip bow friction.
  - `WaveguideTube`: Acoustic bore / wind-instrument waveguide with open-bell reflection inversion.
  - `ModalSynthSimd`: 16..64 damped 2-pole physical resonators evaluated 8-wide in SIMD (`W = 8`),
    parameterized by material presets (Metal, Stone, Wood, Glass), velocity, and impact position.
"""

from std.math import cos, exp, pow, sin, sqrt
from .arena import (
    AUDIO_ALIGN,
    AudioArena,
    PHX_AUD_ERR_INVALID,
    PHX_AUD_ERR_OOM,
    PHX_AUD_OK,
    align_up,
    sanitize_f32_scalar,
    sanitize_f32_simd,
    sanitize_f64_scalar,
    zero_bytes,
)

comptime PHYS_TWO_PI: Float64 = 6.28318530717958647692
comptime PHYS_PI: Float64 = 3.14159265358979323846
comptime MODAL_W: Int = 8
comptime MODAL_MAX_BANKS: Int = 8  # up to 64 modes (8 banks x 8 SIMD lanes)

# Physical material presets for SIMD modal synthesis
comptime MAT_METAL: Int32 = 0
comptime MAT_STONE: Int32 = 1
comptime MAT_WOOD: Int32 = 2
comptime MAT_GLASS: Int32 = 3


struct WaveguideString(Copyable, Movable, TrivialRegisterPassable):
    """Zero-heap Digital Waveguide String (plucked & bowed) with all-pass dispersion & Thiran tuning."""

    var sample_rate: Float64
    var buf_cap: Int  # power of 2
    var mask: Int
    var buf_addr: Int  # [buf_cap] Float32 delay line
    var write_pos: Int
    var delay_samples: Float64
    var decay: Float64
    var brightness: Float64
    var disp_coeff: Float64  # all-pass stiffness dispersion [-0.6 .. 0.6]
    var lp_state: Float64
    var thiran_x1: Float64
    var thiran_y1: Float64
    var disp_x1: Float64
    var disp_y1: Float64
    var rng_state: UInt32
    var active: Bool

    def __init__(out self):
        self.sample_rate = 48000.0
        self.buf_cap = 0
        self.mask = 0
        self.buf_addr = 0
        self.write_pos = 0
        self.delay_samples = 109.0
        self.decay = 0.996
        self.brightness = 0.55
        self.disp_coeff = 0.22
        self.lp_state = 0.0
        self.thiran_x1 = 0.0
        self.thiran_y1 = 0.0
        self.disp_x1 = 0.0
        self.disp_y1 = 0.0
        self.rng_state = 0x12345678
        self.active = False

    @staticmethod
    def _calc_cap(sample_rate: Int, min_freq_hz: Float64) -> Int:
        var mf = min_freq_hz if min_freq_hz >= 20.0 else 20.0
        var need = Int(Float64(sample_rate) / mf) + 32
        var cap = 128
        while cap < need:
            cap <<= 1
        return cap

    @staticmethod
    def required_bytes(sample_rate: Int = 48000, min_freq_hz: Float64 = 32.0) -> Int:
        if sample_rate <= 0:
            return 0
        var cap = WaveguideString._calc_cap(sample_rate, min_freq_hz)
        return align_up(cap * 4, AUDIO_ALIGN) + AUDIO_ALIGN

    def init_in_arena(
        mut self,
        mut arena: AudioArena,
        sample_rate: Int = 48000,
        min_freq_hz: Float64 = 32.0,
    ) -> Int32:
        if sample_rate <= 0:
            return PHX_AUD_ERR_INVALID
        var cap = WaveguideString._calc_cap(sample_rate, min_freq_hz)
        var addr = arena.alloc_f32(cap, True)
        if addr == 0:
            return PHX_AUD_ERR_OOM
        self.sample_rate = Float64(sample_rate)
        self.buf_cap = cap
        self.mask = cap - 1
        self.buf_addr = addr
        self.write_pos = 0
        self.rng_state = 0x6D2B79F5
        self.active = False
        return PHX_AUD_OK

    @always_inline
    def _next_noise(mut self) -> Float64:
        var x = self.rng_state
        x ^= x << 13
        x ^= x >> 17
        x ^= x << 5
        self.rng_state = x
        return (Float64(Int(x & 0xFFFF)) / 32768.0) - 1.0

    def reset(mut self):
        self.lp_state = 0.0
        self.thiran_x1 = 0.0
        self.thiran_y1 = 0.0
        self.disp_x1 = 0.0
        self.disp_y1 = 0.0
        self.write_pos = 0
        self.active = False
        if self.buf_addr != 0:
            zero_bytes(self.buf_addr, self.buf_cap * 4)

    def pluck(
        mut self,
        freq_hz: Float64,
        velocity: Float64 = 0.85,
        pick_pos: Float64 = 0.23,
        brightness: Float64 = 0.6,
        decay: Float64 = 0.996,
        dispersion: Float64 = 0.2,
    ):
        """Excites the waveguide with a pick-position-filtered noise burst (zero allocations)."""
        if self.buf_addr == 0 or freq_hz <= 10.0:
            return
        var d = self.sample_rate / freq_hz
        var max_d = Float64(self.buf_cap - 8)
        if d < 4.0:
            d = 4.0
        elif d > max_d:
            d = max_d
        self.delay_samples = d
        self.brightness = brightness if (brightness >= 0.05 and brightness <= 0.98) else 0.55
        self.decay = decay if (decay >= 0.80 and decay <= 0.9995) else 0.996
        self.disp_coeff = dispersion
        if self.disp_coeff > 0.65:
            self.disp_coeff = 0.65
        elif self.disp_coeff < -0.65:
            self.disp_coeff = -0.65
        self.lp_state = 0.0
        self.thiran_x1 = 0.0
        self.thiran_y1 = 0.0
        self.disp_x1 = 0.0
        self.disp_y1 = 0.0

        var buf = Pointer[Float32, MutUntrackedOrigin](unsafe_from_address=self.buf_addr)
        zero_bytes(self.buf_addr, self.buf_cap * 4)
        var period = Int(d)
        var pick_d = Int(d * (pick_pos if (pick_pos > 0.02 and pick_pos < 0.98) else 0.25))
        if pick_d < 1:
            pick_d = 1
        var vel = velocity if (velocity > 0.0 and velocity <= 2.0) else 0.85
        var sm: Float64 = 0.0
        var b_alpha = 0.2 + 0.75 * self.brightness
        for i in range(period):
            var n = self._next_noise() * vel
            sm = sm + b_alpha * (n - sm)
            var idx = (self.write_pos - i) & self.mask
            buf[unsafe_offset=idx] = Float32(sm)
        # Apply pick-position comb notch (removes harmonics at nodes of pluck point)
        for i in range(period):
            var idx = (self.write_pos - i) & self.mask
            var comb_idx = (idx - pick_d) & self.mask
            var v = Float64(buf[unsafe_offset=idx]) - 0.55 * Float64(buf[unsafe_offset=comb_idx])
            buf[unsafe_offset=idx] = Float32(v)
        self.active = True

    def process_mono(
        mut self,
        out_addr: Int,
        num_frames: Int,
        bow_vel: Float64 = 0.0,
        bow_force: Float64 = 0.0,
    ):
        """Renders plucked decay or continuous stick-slip bowed excitation into mono Float32 buffer."""
        if self.buf_addr == 0 or out_addr == 0 or num_frames <= 0:
            return
        var out = Pointer[Float32, MutUntrackedOrigin](unsafe_from_address=out_addr)
        var buf = Pointer[Float32, MutUntrackedOrigin](unsafe_from_address=self.buf_addr)
        var mask = self.mask
        var d_int = Int(self.delay_samples - 0.5)
        if d_int < 2:
            d_int = 2
        var frac = self.delay_samples - Float64(d_int)
        var eta = (1.0 - frac) / (1.0 + frac)
        var b_lp = self.brightness
        var one_m_b = 1.0 - b_lp
        var dec = self.decay
        var disp = self.disp_coeff
        var use_bow = bow_vel > 1e-4 and bow_force > 1e-4

        for i in range(num_frames):
            var rp = (self.write_pos - d_int) & mask
            var raw = Float64(buf[unsafe_offset=rp])

            # 1. Fractional pitch tuning via 1st-order Thiran all-pass
            var tuned = eta * (raw - self.thiran_y1) + self.thiran_x1
            self.thiran_x1 = raw
            self.thiran_y1 = sanitize_f64_scalar(tuned)

            # 2. Stiffness dispersion via 1st-order all-pass
            var dispersed = disp * (tuned - self.disp_y1) + self.disp_x1
            self.disp_x1 = tuned
            self.disp_y1 = sanitize_f64_scalar(dispersed)

            # 3. Reflection low-pass damping
            self.lp_state = sanitize_f64_scalar(dispersed * b_lp + self.lp_state * one_m_b)
            var fb = self.lp_state * dec

            # 4. Optional stick-slip bow friction reflection (Friedlander-Keller curve)
            if use_bow:
                var dv = bow_vel - fb
                var refl = exp(-4.5 * bow_force * dv * dv)
                fb = fb + 0.35 * dv * refl
                if fb > 1.5:
                    fb = 1.5
                elif fb < -1.5:
                    fb = -1.5

            buf[unsafe_offset=self.write_pos] = sanitize_f32_scalar(Float32(fb))
            self.write_pos = (self.write_pos + 1) & mask
            out[unsafe_offset=i] = sanitize_f32_scalar(Float32(tuned))


struct WaveguideTube(Copyable, Movable, TrivialRegisterPassable):
    """Zero-heap Digital Waveguide Bore / Tube Resonator (clarinet/flute/brass physical model)."""

    var sample_rate: Float64
    var buf_cap: Int
    var mask: Int
    var buf_addr: Int
    var write_pos: Int
    var delay_samples: Float64
    var lp_state: Float64
    var dc_x1: Float64
    var dc_y1: Float64
    var wall_loss: Float64
    var reed_stiffness: Float64

    def __init__(out self):
        self.sample_rate = 48000.0
        self.buf_cap = 0
        self.mask = 0
        self.buf_addr = 0
        self.write_pos = 0
        self.delay_samples = 110.0
        self.lp_state = 0.0
        self.dc_x1 = 0.0
        self.dc_y1 = 0.0
        self.wall_loss = 0.96
        self.reed_stiffness = 0.7

    @staticmethod
    def required_bytes(sample_rate: Int = 48000, min_freq_hz: Float64 = 40.0) -> Int:
        return WaveguideString.required_bytes(sample_rate, min_freq_hz)

    def init_in_arena(
        mut self,
        mut arena: AudioArena,
        sample_rate: Int = 48000,
        min_freq_hz: Float64 = 40.0,
    ) -> Int32:
        if sample_rate <= 0:
            return PHX_AUD_ERR_INVALID
        var cap = WaveguideString._calc_cap(sample_rate, min_freq_hz)
        var addr = arena.alloc_f32(cap, True)
        if addr == 0:
            return PHX_AUD_ERR_OOM
        self.sample_rate = Float64(sample_rate)
        self.buf_cap = cap
        self.mask = cap - 1
        self.buf_addr = addr
        self.write_pos = 0
        self.lp_state = 0.0
        self.dc_x1 = 0.0
        self.dc_y1 = 0.0
        return PHX_AUD_OK

    def set_pitch_hz(mut self, freq_hz: Float64):
        # Closed-open reed tube resonates at half-wavelength (quarter-wave fundamental -> period = sr/(2*f))
        var d = self.sample_rate / (2.0 * (freq_hz if freq_hz >= 40.0 else 40.0))
        var max_d = Float64(self.buf_cap - 4)
        if d < 4.0:
            d = 4.0
        elif d > max_d:
            d = max_d
        self.delay_samples = d

    def process_mono(
        mut self, out_addr: Int, num_frames: Int, breath_pressure: Float64 = 0.65
    ):
        if self.buf_addr == 0 or out_addr == 0 or num_frames <= 0:
            return
        var out = Pointer[Float32, MutUntrackedOrigin](unsafe_from_address=out_addr)
        var buf = Pointer[Float32, MutUntrackedOrigin](unsafe_from_address=self.buf_addr)
        var mask = self.mask
        var d_int = Int(self.delay_samples)
        var frac = self.delay_samples - Float64(d_int)
        var loss = self.wall_loss
        var stiff = self.reed_stiffness

        for i in range(num_frames):
            var r0 = (self.write_pos - d_int) & mask
            var r1 = (r0 - 1) & mask
            var p_ret = Float64(buf[unsafe_offset=r0]) * (1.0 - frac) + Float64(buf[unsafe_offset=r1]) * frac
            # Open-end pressure inversion + bell radiation low-pass
            self.lp_state = sanitize_f64_scalar(0.55 * (-p_ret) + 0.45 * self.lp_state)
            var bell_refl = self.lp_state * loss

            # Nonlinear single-reed reflection table
            var dp = bell_refl - breath_pressure
            var reed = -0.44 * stiff * dp + 0.7
            if reed > 1.0:
                reed = 1.0
            elif reed < -1.0:
                reed = -1.0
            var p_out = breath_pressure + dp * reed
            if p_out > 1.2:
                p_out = 1.2
            elif p_out < -1.2:
                p_out = -1.2

            buf[unsafe_offset=self.write_pos] = sanitize_f32_scalar(Float32(p_out))
            self.write_pos = (self.write_pos + 1) & mask

            # DC blocker on radiated bore output
            var dc_y = p_ret - self.dc_x1 + 0.995 * self.dc_y1
            self.dc_x1 = p_ret
            self.dc_y1 = sanitize_f64_scalar(dc_y)
            out[unsafe_offset=i] = sanitize_f32_scalar(Float32(dc_y * 0.6))


struct ModalSynthSimd(Copyable, Movable, TrivialRegisterPassable):
    """Zero-heap SIMD Modal Synthesizer (`16..64` coupled 2-pole resonators in W=8 SIMD banks).

    Generates procedural physical impacts (Metal, Stone, Wood, Glass) directly from eigenfrequencies,
    per-mode damping, impact velocity, and strike position — zero WAV banks needed.
    """

    var sample_rate: Float64
    var num_modes: Int
    var num_banks: Int  # num_modes // 8 (2..8)
    # Arena-backed SoA arrays of length `num_modes` (64B-aligned for W=8 SIMD load/store):
    var a1_addr: Int     # 2 * r * cos(w)
    var a2_addr: Int     # -r * r
    var gain_addr: Int   # per-mode strike excitation weight
    var y1_addr: Int     # state y[n-1]
    var y2_addr: Int     # state y[n-2]
    var base_freq_addr: Int
    var base_tau_addr: Int
    var base_amp_addr: Int
    var exc_rem: Int     # remaining contact-pulse samples
    var exc_vel: Float32
    var exc_len: Int

    def __init__(out self):
        self.sample_rate = 48000.0
        self.num_modes = 0
        self.num_banks = 0
        self.a1_addr = 0
        self.a2_addr = 0
        self.gain_addr = 0
        self.y1_addr = 0
        self.y2_addr = 0
        self.base_freq_addr = 0
        self.base_tau_addr = 0
        self.base_amp_addr = 0
        self.exc_rem = 0
        self.exc_vel = Float32(0.0)
        self.exc_len = 8

    @staticmethod
    def required_bytes(num_modes: Int = 32) -> Int:
        var m = num_modes
        if m < 16 or m > 64 or (m % MODAL_W) != 0:
            return 0
        return 8 * align_up(m * 4, AUDIO_ALIGN) + AUDIO_ALIGN

    def init_in_arena(
        mut self,
        mut arena: AudioArena,
        sample_rate: Int = 48000,
        num_modes: Int = 32,
        material: Int32 = MAT_METAL,
    ) -> Int32:
        if sample_rate <= 0 or num_modes < 16 or num_modes > 64 or (num_modes % MODAL_W) != 0:
            return PHX_AUD_ERR_INVALID
        self.a1_addr = arena.alloc_f32(num_modes, True)
        self.a2_addr = arena.alloc_f32(num_modes, True)
        self.gain_addr = arena.alloc_f32(num_modes, True)
        self.y1_addr = arena.alloc_f32(num_modes, True)
        self.y2_addr = arena.alloc_f32(num_modes, True)
        self.base_freq_addr = arena.alloc_f32(num_modes, True)
        self.base_tau_addr = arena.alloc_f32(num_modes, True)
        self.base_amp_addr = arena.alloc_f32(num_modes, True)
        if self.a1_addr == 0 or self.base_amp_addr == 0:
            return PHX_AUD_ERR_OOM

        self.sample_rate = Float64(sample_rate)
        self.num_modes = num_modes
        self.num_banks = num_modes // MODAL_W
        self.exc_rem = 0
        self.exc_vel = Float32(0.0)
        self.exc_len = 8
        self.load_material_preset(material)
        return PHX_AUD_OK

    def load_material_preset(mut self, material: Int32):
        """Populates physically calibrated eigenfrequency ratios & damping times for the material."""
        var fp = Pointer[Float32, MutUntrackedOrigin](unsafe_from_address=self.base_freq_addr)
        var tp = Pointer[Float32, MutUntrackedOrigin](unsafe_from_address=self.base_tau_addr)
        var ap = Pointer[Float32, MutUntrackedOrigin](unsafe_from_address=self.base_amp_addr)

        for k in range(self.num_modes):
            var kf = Float64(k + 1)
            var f0: Float64
            var tau: Float64
            var amp: Float64
            if material == MAT_METAL:
                # Chladni plate / steel bar inharmonic modal distribution
                f0 = 320.0 * pow(kf, 1.38) * (1.0 + 0.03 * sin(kf * 2.1))
                tau = 1.6 / pow(kf, 0.55)
                amp = 1.0 / pow(kf, 0.55)
            elif material == MAT_STONE:
                # Dense granite block: compact stiff modes, rapid viscoelastic decay
                f0 = 190.0 * pow(kf, 1.24) * (1.0 + 0.07 * cos(kf * 3.7))
                tau = 0.14 / pow(kf, 0.70)
                amp = 1.0 / pow(kf, 0.75)
            elif material == MAT_WOOD:
                # Marimba/oak bar: prominent fundamental + strong high-frequency internal loss
                f0 = 240.0 * pow(kf, 1.48) * (1.0 + 0.04 * sin(kf * 1.7))
                tau = 0.28 / pow(kf, 1.05)
                amp = 1.0 / pow(kf, 0.90)
            else:  # MAT_GLASS
                # High-Q thin glass shell: bright crystalline partial clusters
                f0 = 680.0 * pow(kf, 1.18) * (1.0 + 0.015 * sin(kf * 4.3))
                tau = 2.2 / pow(kf, 0.45)
                amp = 1.0 / pow(kf, 0.50)

            fp[unsafe_offset=k] = Float32(f0)
            tp[unsafe_offset=k] = Float32(tau)
            ap[unsafe_offset=k] = Float32(amp)

        self._rebuild_coeffs(1.0, 0.31)

    def _rebuild_coeffs(mut self, pitch_scale: Float64, hit_pos: Float64):
        var fp = Pointer[Float32, ImmutAnyOrigin](unsafe_from_address=self.base_freq_addr)
        var tp = Pointer[Float32, ImmutAnyOrigin](unsafe_from_address=self.base_tau_addr)
        var ap = Pointer[Float32, ImmutAnyOrigin](unsafe_from_address=self.base_amp_addr)
        var a1p = Pointer[Float32, MutUntrackedOrigin](unsafe_from_address=self.a1_addr)
        var a2p = Pointer[Float32, MutUntrackedOrigin](unsafe_from_address=self.a2_addr)
        var gp = Pointer[Float32, MutUntrackedOrigin](unsafe_from_address=self.gain_addr)

        var nyq = 0.46 * self.sample_rate
        var norm = 0.22 / sqrt(Float64(self.num_modes))
        for k in range(self.num_modes):
            var f = Float64(fp[unsafe_offset=k]) * pitch_scale
            var tau = Float64(tp[unsafe_offset=k])
            if f >= nyq or f < 20.0:
                a1p[unsafe_offset=k] = Float32(0.0)
                a2p[unsafe_offset=k] = Float32(0.0)
                gp[unsafe_offset=k] = Float32(0.0)
                continue
            var w = PHYS_TWO_PI * f / self.sample_rate
            var r = exp(-1.0 / (self.sample_rate * (tau if tau > 0.002 else 0.002)))
            if r > 0.999985:
                r = 0.999985
            a1p[unsafe_offset=k] = Float32(2.0 * r * cos(w))
            a2p[unsafe_offset=k] = Float32(-r * r)
            # Spatial eigenmode coupling sin(k * pi * hit_pos)
            var modal_shape = sin(Float64(k + 1) * PHYS_PI * hit_pos)
            var abs_shape = -modal_shape if modal_shape < 0.0 else modal_shape
            gp[unsafe_offset=k] = Float32(Float64(ap[unsafe_offset=k]) * (0.25 + 0.75 * abs_shape) * norm * sin(w))

    def strike(
        mut self,
        velocity: Float64 = 0.85,
        hit_pos: Float64 = 0.31,
        pitch_scale: Float64 = 1.0,
    ):
        """Triggers a physical impact with velocity-dependent contact pulse and spatial mode coupling."""
        if self.a1_addr == 0:
            return
        var ps = pitch_scale if (pitch_scale >= 0.25 and pitch_scale <= 4.0) else 1.0
        var hp = hit_pos if (hit_pos >= 0.05 and hit_pos <= 0.95) else 0.31
        self._rebuild_coeffs(ps, hp)
        var v = velocity if (velocity > 0.0 and velocity <= 2.0) else 0.85
        # Harder hits -> shorter, brighter Hertzian contact pulse (4..16 samples)
        var clen = Int(16.0 - 10.0 * (v if v <= 1.0 else 1.0))
        if clen < 4:
            clen = 4
        self.exc_len = clen
        self.exc_rem = clen
        self.exc_vel = Float32(v)

    def reset(mut self):
        if self.y1_addr != 0:
            zero_bytes(self.y1_addr, self.num_modes * 4)
            zero_bytes(self.y2_addr, self.num_modes * 4)
        self.exc_rem = 0

    def process_mono(mut self, out_addr: Int, num_frames: Int, ext_exc_addr: Int = 0):
        """Renders all 16..64 physical modes in W=8 SIMD parallel banks (zero heap)."""
        if self.a1_addr == 0 or out_addr == 0 or num_frames <= 0:
            return
        var out = Pointer[Float32, MutUntrackedOrigin](unsafe_from_address=out_addr)
        var ext = Pointer[Float32, ImmutAnyOrigin](unsafe_from_address=ext_exc_addr)
        var a1p = Pointer[Float32, ImmutAnyOrigin](unsafe_from_address=self.a1_addr)
        var a2p = Pointer[Float32, ImmutAnyOrigin](unsafe_from_address=self.a2_addr)
        var gp = Pointer[Float32, ImmutAnyOrigin](unsafe_from_address=self.gain_addr)
        var y1p = Pointer[Float32, MutUntrackedOrigin](unsafe_from_address=self.y1_addr)
        var y2p = Pointer[Float32, MutUntrackedOrigin](unsafe_from_address=self.y2_addr)
        var nb = self.num_banks

        for i in range(num_frames):
            var exc: Float32 = Float32(0.0)
            if self.exc_rem > 0:
                var idx = self.exc_len - self.exc_rem
                # Half-sine Hertzian impact pulse
                exc = self.exc_vel * Float32(sin(PHYS_PI * Float64(idx + 1) / Float64(self.exc_len + 1)))
                self.exc_rem -= 1
            if ext_exc_addr != 0:
                exc += ext[unsafe_offset=i]

            var exc_v = SIMD[DType.float32, MODAL_W](exc)
            var sum_v = SIMD[DType.float32, MODAL_W](0.0)
            for b in range(nb):
                var off = b * MODAL_W
                var a1 = a1p.unsafe_offset(off).unsafe_load[width=MODAL_W]()
                var a2 = a2p.unsafe_offset(off).unsafe_load[width=MODAL_W]()
                var g = gp.unsafe_offset(off).unsafe_load[width=MODAL_W]()
                var y1 = y1p.unsafe_offset(off).unsafe_load[width=MODAL_W]()
                var y2 = y2p.unsafe_offset(off).unsafe_load[width=MODAL_W]()
                var y0 = sanitize_f32_simd[MODAL_W](a1 * y1 + a2 * y2 + g * exc_v)
                y2p.unsafe_offset(off).unsafe_store(y1)
                y1p.unsafe_offset(off).unsafe_store(y0)
                sum_v += y0
            out[unsafe_offset=i] = sanitize_f32_scalar(sum_v.reduce_add())
