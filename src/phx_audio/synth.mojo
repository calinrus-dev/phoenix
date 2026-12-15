"""Freestanding Zero-Heap SIMD 8-Voice Polyphonic Synthesizer (`W = 8` voices in parallel!).

Features:
  - PolyBLEP anti-aliased oscillators (Sine, Saw, Square, Triangle) computed 8-wide in SIMD
  - Spectrally mipmapped Wavetable Bank (8 octave-bandlimited mip tables in AudioArena, zero aliasing)
  - 2-operator FM / Phase Modulation directly in the 8-wide SIMD voice core
  - 8-wide SIMD ADSR envelopes, 8-wide SIMD LFOs, and 8-wide SIMD Cytomic ZDF SVF low-pass filter
  - Sample-accurate `AudioEvent` support (NOTE_ON, NOTE_OFF, PITCH_BEND, CC)
"""

from std.math import cos, exp, floor, log2, pow, sin, tan
from std.utils import StaticTuple
from .arena import (
    AUDIO_ALIGN,
    AudioArena,
    PHX_AUD_ERR_INVALID,
    PHX_AUD_ERR_OOM,
    PHX_AUD_OK,
    align_up,
    sanitize_f32_simd,
)
from .clock import (
    AudioEvent,
    EV_CC,
    EV_NOTE_OFF,
    EV_NOTE_ON,
    EV_PITCH_BEND,
    EventBlockBuffer,
)

comptime SYNTH_W: Int = 8
comptime SYNTH_TWO_PI: Float64 = 6.28318530717958647692
comptime SYNTH_PI: Float64 = 3.14159265358979323846

# Oscillator waveforms
comptime WAVE_SINE: Int32 = 0
comptime WAVE_SAW: Int32 = 1
comptime WAVE_SQUARE: Int32 = 2
comptime WAVE_TRIANGLE: Int32 = 3
comptime WAVE_WAVETABLE: Int32 = 4

# ADSR envelope states
comptime ENV_IDLE: Int32 = 0
comptime ENV_ATTACK: Int32 = 1
comptime ENV_DECAY: Int32 = 2
comptime ENV_SUSTAIN: Int32 = 3
comptime ENV_RELEASE: Int32 = 4

comptime WT_SIZE: Int = 256
comptime WT_MASK: Int = 255
comptime WT_MIPS: Int = 8  # 8 octave-bandlimited mip levels (harmonics: 128, 64, 32, 16, 8, 4, 2, 1)


@always_inline
def _midi_to_hz(note: Float64) -> Float64:
    return 440.0 * pow(2.0, (note - 69.0) / 12.0)


@always_inline
def _polyblep_simd(t: SIMD[DType.float32, SYNTH_W], dt: SIMD[DType.float32, SYNTH_W]) -> SIMD[DType.float32, SYNTH_W]:
    """8-wide SIMD 2nd-order Polynomial Band-Limited Step (PolyBLEP) residual."""
    var zero = SIMD[DType.float32, SYNTH_W](0.0)
    var one = SIMD[DType.float32, SYNTH_W](1.0)
    var safe_dt = dt.gt(SIMD[DType.float32, SYNTH_W](1e-7)).select(dt, SIMD[DType.float32, SYNTH_W](1e-7))

    var m_lo = t.lt(safe_dt)
    var u_lo = t / safe_dt
    var blep_lo = u_lo + u_lo - u_lo * u_lo - one

    var m_hi = t.gt(one - safe_dt)
    var u_hi = (t - one) / safe_dt
    var blep_hi = u_hi * u_hi + u_hi + u_hi + one

    return m_lo.select(blep_lo, m_hi.select(blep_hi, zero))


struct WavetableBank(Copyable, Movable, TrivialRegisterPassable):
    """Zero-heap spectrally mipmapped wavetable (8 bandlimited octave tables x 256 samples)."""

    var tables_addr: Int  # [WT_MIPS * WT_SIZE] Float32

    def __init__(out self):
        self.tables_addr = 0

    @staticmethod
    def required_bytes() -> Int:
        return align_up(WT_MIPS * WT_SIZE * 4, AUDIO_ALIGN) + AUDIO_ALIGN

    def init_saw_mipmaps(mut self, mut arena: AudioArena) -> Int32:
        """Synthesizes 8 alias-free bandlimited sawtooth mipmaps directly into `AudioArena`."""
        var addr = arena.alloc_f32(WT_MIPS * WT_SIZE, True)
        if addr == 0:
            return PHX_AUD_ERR_OOM
        var ptr = Pointer[Float32, MutUntrackedOrigin](unsafe_from_address=addr)
        for mip in range(WT_MIPS):
            var max_harm = 128 >> mip
            if max_harm < 1:
                max_harm = 1
            var base = mip * WT_SIZE
            var peak: Float64 = 0.0
            for i in range(WT_SIZE):
                var ph = SYNTH_TWO_PI * Float64(i) / Float64(WT_SIZE)
                var s: Float64 = 0.0
                for h in range(1, max_harm + 1):
                    # Lanczos sigma-factor window eliminates Gibbs overshoot
                    var sig_x = SYNTH_PI * Float64(h) / Float64(max_harm + 1)
                    var sigma = sin(sig_x) / sig_x
                    var sign: Float64 = 1.0 if ((h & 1) == 1) else -1.0
                    s += sign * sigma * sin(Float64(h) * ph) / Float64(h)
                ptr[unsafe_offset=base + i] = Float32(s)
                var a = -s if s < 0.0 else s
                if a > peak:
                    peak = a
            if peak > 1e-6:
                var inv = Float32(0.95 / peak)
                for i in range(WT_SIZE):
                    ptr[unsafe_offset=base + i] = ptr[unsafe_offset=base + i] * inv
        self.tables_addr = addr
        return PHX_AUD_OK

    @always_inline
    def sample_lane(self, phase01: Float32, dt: Float32) -> Float32:
        if self.tables_addr == 0:
            return Float32(0.0)
        # Select mip level where max harmonic <= Nyquist (0.5 / dt)
        var max_h = 0.48 / (Float64(dt) if dt > Float32(1e-6) else 1e-6)
        var mip_f = 7.0 - log2(max_h if max_h >= 1.0 else 1.0)
        if mip_f < 0.0:
            mip_f = 0.0
        elif mip_f > Float64(WT_MIPS - 1):
            mip_f = Float64(WT_MIPS - 1)
        var m0 = Int(mip_f)
        if m0 < 0:
            m0 = 0
        elif m0 >= WT_MIPS:
            m0 = WT_MIPS - 1
        var m1 = m0 + 1 if m0 + 1 < WT_MIPS else m0
        var mfrac = Float32(mip_f - Float64(m0))

        var pos = (phase01 - Float32(Int(phase01))) * Float32(WT_SIZE)
        if pos < Float32(0.0):
            pos += Float32(WT_SIZE)
        var i0 = Int(pos) & WT_MASK
        var i1 = (i0 + 1) & WT_MASK
        var pfrac = pos - Float32(Int(pos))

        var ptr = Pointer[Float32, ImmutAnyOrigin](unsafe_from_address=self.tables_addr)
        var b0 = m0 * WT_SIZE
        var b1 = m1 * WT_SIZE
        var v0 = ptr[unsafe_offset=b0 + i0] + (ptr[unsafe_offset=b0 + i1] - ptr[unsafe_offset=b0 + i0]) * pfrac
        var v1 = ptr[unsafe_offset=b1 + i0] + (ptr[unsafe_offset=b1 + i1] - ptr[unsafe_offset=b1 + i0]) * pfrac
        return v0 + (v1 - v0) * mfrac


struct PolySynthSimd8(Copyable, Movable):
    """8-Voice SIMD Polyphonic Synthesizer (`W = 8` voices evaluated in lockstep SIMD registers)."""

    var sample_rate: Float64
    var waveform: Int32
    var wavetable: WavetableBank
    var fm_ratio: Float32
    var fm_index: Float32

    # ADSR & LFO & Filter patch parameters
    var attack_sec: Float32
    var decay_sec: Float32
    var sustain_lvl: Float32
    var release_sec: Float32
    var lfo_rate_hz: Float32
    var lfo_pitch_depth: Float32   # in semitones
    var lfo_cutoff_depth: Float32  # in Hz
    var filter_cutoff_hz: Float32
    var filter_q: Float32
    var filter_env_hz: Float32
    var pitch_bend_semi: Float32
    var master_gain: Float32

    # Per-voice SIMD state (8 voices in parallel!)
    var osc_phase: SIMD[DType.float32, SYNTH_W]
    var mod_phase: SIMD[DType.float32, SYNTH_W]
    var lfo_phase: SIMD[DType.float32, SYNTH_W]
    var base_note: SIMD[DType.float32, SYNTH_W]
    var velocity: SIMD[DType.float32, SYNTH_W]
    var tri_int: SIMD[DType.float32, SYNTH_W]
    var env_val: SIMD[DType.float32, SYNTH_W]
    var env_stage: SIMD[DType.int32, SYNTH_W]
    var svf_ic1: SIMD[DType.float32, SYNTH_W]
    var svf_ic2: SIMD[DType.float32, SYNTH_W]
    var voice_notes: StaticTuple[Int16, SYNTH_W]
    var voice_age: StaticTuple[UInt32, SYNTH_W]
    var voice_pan_l: SIMD[DType.float32, SYNTH_W]
    var voice_pan_r: SIMD[DType.float32, SYNTH_W]
    var age_counter: UInt32

    def __init__(out self, sample_rate: Float64 = 48000.0):
        self.sample_rate = sample_rate if sample_rate > 100.0 else 48000.0
        self.waveform = WAVE_SAW
        self.wavetable = WavetableBank()
        self.fm_ratio = Float32(2.0)
        self.fm_index = Float32(0.0)
        self.attack_sec = Float32(0.005)
        self.decay_sec = Float32(0.12)
        self.sustain_lvl = Float32(0.65)
        self.release_sec = Float32(0.18)
        self.lfo_rate_hz = Float32(5.0)
        self.lfo_pitch_depth = Float32(0.0)
        self.lfo_cutoff_depth = Float32(0.0)
        self.filter_cutoff_hz = Float32(6000.0)
        self.filter_q = Float32(0.85)
        self.filter_env_hz = Float32(2500.0)
        self.pitch_bend_semi = Float32(0.0)
        self.master_gain = Float32(0.25)

        self.osc_phase = SIMD[DType.float32, SYNTH_W](0.0)
        self.mod_phase = SIMD[DType.float32, SYNTH_W](0.0)
        self.lfo_phase = SIMD[DType.float32, SYNTH_W](0.0)
        self.base_note = SIMD[DType.float32, SYNTH_W](60.0)
        self.velocity = SIMD[DType.float32, SYNTH_W](0.0)
        self.tri_int = SIMD[DType.float32, SYNTH_W](0.0)
        self.env_val = SIMD[DType.float32, SYNTH_W](0.0)
        self.env_stage = SIMD[DType.int32, SYNTH_W](ENV_IDLE)
        self.svf_ic1 = SIMD[DType.float32, SYNTH_W](0.0)
        self.svf_ic2 = SIMD[DType.float32, SYNTH_W](0.0)
        self.voice_notes = StaticTuple[Int16, SYNTH_W](fill=-1)
        self.voice_age = StaticTuple[UInt32, SYNTH_W](fill=0)
        # Subtle stereo spread across the 8 voices
        self.voice_pan_l = SIMD[DType.float32, SYNTH_W](0.85, 0.55, 0.78, 0.62, 0.72, 0.68, 0.80, 0.58)
        self.voice_pan_r = SIMD[DType.float32, SYNTH_W](0.55, 0.85, 0.62, 0.78, 0.68, 0.72, 0.58, 0.80)
        self.age_counter = 1

    @staticmethod
    def required_bytes() -> Int:
        return WavetableBank.required_bytes()

    def init_in_arena(mut self, mut arena: AudioArena, sample_rate: Float64 = 48000.0) -> Int32:
        if sample_rate <= 0.0:
            return PHX_AUD_ERR_INVALID
        self = PolySynthSimd8(sample_rate)
        return self.wavetable.init_saw_mipmaps(arena)

    def active_voices(self) -> Int:
        var cnt = 0
        for v in range(SYNTH_W):
            if self.env_stage[v] != ENV_IDLE:
                cnt += 1
        return cnt

    def note_on(mut self, midi_note: Int16, velocity: Float32):
        # Pick idle voice, else steal oldest releasing or oldest active voice
        var slot = -1
        for v in range(SYNTH_W):
            if self.env_stage[v] == ENV_IDLE:
                slot = v
                break
        if slot < 0:
            var oldest_age: UInt32 = 0xFFFFFFFF
            for v in range(SYNTH_W):
                if self.env_stage[v] == ENV_RELEASE and self.voice_age[v] < oldest_age:
                    oldest_age = self.voice_age[v]
                    slot = v
        if slot < 0:
            var oldest_age: UInt32 = 0xFFFFFFFF
            for v in range(SYNTH_W):
                if self.voice_age[v] < oldest_age:
                    oldest_age = self.voice_age[v]
                    slot = v

        self.voice_notes[slot] = midi_note
        self.voice_age[slot] = self.age_counter
        self.age_counter += 1
        self.base_note[slot] = Float32(midi_note)
        self.velocity[slot] = velocity if velocity > Float32(0.0) else Float32(0.8)
        self.osc_phase[slot] = Float32(0.0)
        self.mod_phase[slot] = Float32(0.0)
        self.lfo_phase[slot] = Float32(0.0)
        self.tri_int[slot] = Float32(0.0)
        self.env_stage[slot] = ENV_ATTACK
        self.svf_ic1[slot] = Float32(0.0)
        self.svf_ic2[slot] = Float32(0.0)

    def note_off(mut self, midi_note: Int16):
        for v in range(SYNTH_W):
            if self.voice_notes[v] == midi_note and self.env_stage[v] != ENV_IDLE:
                self.env_stage[v] = ENV_RELEASE

    def apply_event(mut self, ev: AudioEvent):
        if ev.kind == EV_NOTE_ON:
            if ev.value0 <= Float32(0.0):
                self.note_off(ev.key_or_cc)
            else:
                self.note_on(ev.key_or_cc, ev.value0)
        elif ev.kind == EV_NOTE_OFF:
            self.note_off(ev.key_or_cc)
        elif ev.kind == EV_PITCH_BEND:
            self.pitch_bend_semi = ev.value0
        elif ev.kind == EV_CC:
            if ev.key_or_cc == 1:  # Mod wheel -> vibrato depth
                self.lfo_pitch_depth = ev.value0 * Float32(0.5)
            elif ev.key_or_cc == 74:  # Brightness / cutoff CC
                self.filter_cutoff_hz = Float32(150.0) + ev.value0 * Float32(14000.0)
            elif ev.key_or_cc == 71:  # Resonance CC
                self.filter_q = Float32(0.5) + ev.value0 * Float32(6.0)

    def render_planar_stereo(
        mut self,
        left_addr: Int,
        right_addr: Int,
        num_frames: Int,
        ref events: EventBlockBuffer,
        accumulate: Bool = False,
    ):
        """Renders all 8 voices simultaneously in W=8 SIMD with sample-accurate event dispatch."""
        var lp = Pointer[Float32, MutUntrackedOrigin](unsafe_from_address=left_addr)
        var rp = Pointer[Float32, MutUntrackedOrigin](unsafe_from_address=right_addr)
        var sr_f32 = Float32(self.sample_rate)
        var inv_sr = Float32(1.0 / self.sample_rate)
        var att_step = Float32(1.0) / (self.attack_sec * sr_f32 if self.attack_sec * sr_f32 > Float32(1.0) else Float32(1.0))
        var dec_step = (Float32(1.0) - self.sustain_lvl) / (self.decay_sec * sr_f32 if self.decay_sec * sr_f32 > Float32(1.0) else Float32(1.0))
        var rel_step = Float32(1.0) / (self.release_sec * sr_f32 if self.release_sec * sr_f32 > Float32(1.0) else Float32(1.0))
        var lfo_inc = SIMD[DType.float32, SYNTH_W](self.lfo_rate_hz * inv_sr)
        var two_pi_v = SIMD[DType.float32, SYNTH_W](Float32(SYNTH_TWO_PI))
        var one_v = SIMD[DType.float32, SYNTH_W](1.0)
        var zero_v = SIMD[DType.float32, SYNTH_W](0.0)
        var k_svf = SIMD[DType.float32, SYNTH_W](Float32(1.0) / (self.filter_q if self.filter_q > Float32(0.1) else Float32(0.1)))
        var ev_idx = 0

        for i in range(num_frames):
            # Sample-accurate event dispatch at exact offset `i`
            while ev_idx < events.count and Int(events.get(ev_idx).sample_offset) <= i:
                self.apply_event(events.get(ev_idx))
                ev_idx += 1

            # 1. Advance 8-wide SIMD ADSR envelopes
            var st = self.env_stage
            var env = self.env_val
            var is_att = st.eq(SIMD[DType.int32, SYNTH_W](ENV_ATTACK))
            var is_dec = st.eq(SIMD[DType.int32, SYNTH_W](ENV_DECAY))
            var is_rel = st.eq(SIMD[DType.int32, SYNTH_W](ENV_RELEASE))

            env = is_att.select(env + SIMD[DType.float32, SYNTH_W](att_step), env)
            var att_done = is_att & env.ge(one_v)
            env = att_done.select(one_v, env)
            st = att_done.select(SIMD[DType.int32, SYNTH_W](ENV_DECAY), st)

            var sus_v = SIMD[DType.float32, SYNTH_W](self.sustain_lvl)
            env = is_dec.select(env - SIMD[DType.float32, SYNTH_W](dec_step), env)
            var dec_done = is_dec & env.le(sus_v)
            env = dec_done.select(sus_v, env)
            st = dec_done.select(SIMD[DType.int32, SYNTH_W](ENV_SUSTAIN), st)

            env = is_rel.select(env - SIMD[DType.float32, SYNTH_W](rel_step), env)
            var rel_done = is_rel & env.le(zero_v)
            env = rel_done.select(zero_v, env)
            st = rel_done.select(SIMD[DType.int32, SYNTH_W](ENV_IDLE), st)

            self.env_val = env
            self.env_stage = st
            var active_mask = st.ne(SIMD[DType.int32, SYNTH_W](ENV_IDLE))

            # 2. Advance 8-wide LFO + compute pitch-bent / vibrato phase increments
            var lfo_ph = self.lfo_phase + lfo_inc
            lfo_ph = lfo_ph.ge(one_v).select(lfo_ph - one_v, lfo_ph)
            self.lfo_phase = lfo_ph
            var lfo_val = sin(lfo_ph * two_pi_v)

            var eff_note = self.base_note + SIMD[DType.float32, SYNTH_W](self.pitch_bend_semi) + lfo_val * SIMD[DType.float32, SYNTH_W](self.lfo_pitch_depth)
            var dt = SIMD[DType.float32, SYNTH_W](0.0)
            for lane in range(SYNTH_W):
                var hz = _midi_to_hz(Float64(eff_note[lane]))
                var d = Float32(hz / self.sample_rate)
                if d > Float32(0.45):
                    d = Float32(0.45)
                dt[lane] = d

            # 3. 2-Operator FM / Phase Modulation
            var mph = self.mod_phase + dt * SIMD[DType.float32, SYNTH_W](self.fm_ratio)
            mph = mph - floor(mph)
            self.mod_phase = mph
            var pm = sin(mph * two_pi_v) * SIMD[DType.float32, SYNTH_W](self.fm_index * Float32(0.15915494))

            var ph = self.osc_phase + dt
            ph = ph - floor(ph)
            self.osc_phase = ph
            var raw_mod = ph + pm
            var mod_ph = raw_mod - floor(raw_mod)

            # 4. 8-wide SIMD Oscillator (PolyBLEP or Mipmapped Wavetable)
            var osc = zero_v
            if self.waveform == WAVE_SINE:
                osc = sin(mod_ph * two_pi_v)
            elif self.waveform == WAVE_SAW:
                osc = mod_ph * Float32(2.0) - one_v - _polyblep_simd(mod_ph, dt)
            elif self.waveform == WAVE_SQUARE:
                var sq = mod_ph.lt(SIMD[DType.float32, SYNTH_W](0.5)).select(one_v, SIMD[DType.float32, SYNTH_W](-1.0))
                var ph_half = mod_ph + SIMD[DType.float32, SYNTH_W](0.5)
                ph_half = ph_half.ge(one_v).select(ph_half - one_v, ph_half)
                osc = sq + _polyblep_simd(mod_ph, dt) - _polyblep_simd(ph_half, dt)
            elif self.waveform == WAVE_TRIANGLE:
                var sq = mod_ph.lt(SIMD[DType.float32, SYNTH_W](0.5)).select(one_v, SIMD[DType.float32, SYNTH_W](-1.0))
                var ph_half = mod_ph + SIMD[DType.float32, SYNTH_W](0.5)
                ph_half = ph_half.ge(one_v).select(ph_half - one_v, ph_half)
                var bsq = sq + _polyblep_simd(mod_ph, dt) - _polyblep_simd(ph_half, dt)
                self.tri_int = self.tri_int * (one_v - dt) + bsq * (dt * Float32(4.0))
                osc = self.tri_int
            else:  # WAVE_WAVETABLE
                for lane in range(SYNTH_W):
                    osc[lane] = self.wavetable.sample_lane(mod_ph[lane], dt[lane])

            # 5. 8-wide SIMD Cytomic ZDF SVF Low-Pass Filter per voice
            var fc = (
                SIMD[DType.float32, SYNTH_W](self.filter_cutoff_hz)
                + env * SIMD[DType.float32, SYNTH_W](self.filter_env_hz)
                + lfo_val * SIMD[DType.float32, SYNTH_W](self.lfo_cutoff_depth)
            )
            fc = fc.clamp(Float32(30.0), Float32(0.42) * sr_f32)
            var g = tan(fc * SIMD[DType.float32, SYNTH_W](Float32(SYNTH_PI) * inv_sr))
            var a1 = one_v / (one_v + g * (g + k_svf))
            var a2 = g * a1
            var a3 = g * a2
            var v3 = osc - self.svf_ic2
            var v1 = a1 * self.svf_ic1 + a2 * v3
            var v2 = self.svf_ic2 + a2 * self.svf_ic1 + a3 * v3
            self.svf_ic1 = sanitize_f32_simd[SYNTH_W](v1 * Float32(2.0) - self.svf_ic1)
            self.svf_ic2 = sanitize_f32_simd[SYNTH_W](v2 * Float32(2.0) - self.svf_ic2)

            var voice_out = active_mask.select(v2 * env * self.velocity, zero_v)
            var sum_l = (voice_out * self.voice_pan_l).reduce_add() * self.master_gain
            var sum_r = (voice_out * self.voice_pan_r).reduce_add() * self.master_gain
            if accumulate:
                lp[unsafe_offset=i] = lp[unsafe_offset=i] + sum_l
                rp[unsafe_offset=i] = rp[unsafe_offset=i] + sum_r
            else:
                lp[unsafe_offset=i] = sum_l
                rp[unsafe_offset=i] = sum_r
