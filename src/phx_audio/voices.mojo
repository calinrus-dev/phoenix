"""Freestanding Zero-Heap Polyphonic RT Voice Pool (64..256 voices, RAM clips + Lock-Free Streaming).

Features:
  - Sample-accurate `sample_offset` voice start and stop within any block
  - Live continuous pitch / sample-rate resampling via 4-point cubic Hermite interpolation
  - Automatic 5 ms anti-click linear fade-in / fade-out envelopes
  - Priority-based voice stealing (steals lowest priority -> releasing -> quietest/oldest)
  - Supports both in-RAM Float32 clips and lock-free `AudioPcmRing` streaming voices
"""

from std.math import cos, sin
from std.utils import StaticTuple
from .arena import (
    AUDIO_ALIGN,
    AudioArena,
    AudioBlock,
    PHX_AUD_ERR_CAPACITY,
    PHX_AUD_ERR_INVALID,
    PHX_AUD_ERR_NOT_READY,
    PHX_AUD_ERR_OOM,
    PHX_AUD_OK,
    align_up,
    sanitize_f32_scalar,
)
from .ring import AudioPcmRing

comptime VOICE_STATE_IDLE: Int32 = 0
comptime VOICE_STATE_PLAYING: Int32 = 1
comptime VOICE_STATE_RELEASING: Int32 = 2

comptime VOICE_SRC_CLIP: Int32 = 0
comptime VOICE_SRC_STREAM: Int32 = 1

comptime MIN_VOICES: Int = 1
comptime MAX_VOICES_CAP: Int = 256
comptime QUARTER_PI_F64: Float64 = 0.78539816339744830962


@always_inline
def _hermite4(y0: Float64, y1: Float64, y2: Float64, y3: Float64, t: Float64) -> Float64:
    """4-point, 3rd-order Catmull-Rom / Hermite fractional sample interpolation."""
    var c0 = y1
    var c1 = 0.5 * (y2 - y0)
    var c2 = y0 - 2.5 * y1 + 2.0 * y2 - 0.5 * y3
    var c3 = 0.5 * (y3 - y0) + 1.5 * (y1 - y2)
    return ((c3 * t + c2) * t + c1) * t + c0


@fieldwise_init
struct AudioClipDesc(Copyable, Movable, TrivialRegisterPassable):
    """Caller-owned Float32 interleaved PCM clip descriptor (zero heap)."""

    var pcm_addr: Int
    var num_frames: Int
    var channels: Int
    var sample_rate: Int
    var looping: Bool

    @staticmethod
    def empty() -> Self:
        return Self(0, 0, 0, 48000, False)


struct VoiceSlot(Copyable, Movable, TrivialRegisterPassable):
    """Single polyphonic voice state stored contiguously inside `AudioArena`."""

    var state: Int32
    var src_kind: Int32
    var voice_id: Int32
    var bus_id: Int32
    var priority: Int32
    var age_blocks: UInt32
    var start_delay: Int32  # exact sample_offset remaining before playback starts
    var stop_delay: Int32   # >= 0: exact sample_offset remaining before fade-out begins (-1 = none)

    # Clip playback state
    var clip: AudioClipDesc
    var pos_frames: Float64  # fractional frame cursor into RAM clip
    var pitch_ratio: Float64  # combined (src_sr / eng_sr) * user_pitch

    # Streaming playback state (4-frame sliding stereo window for Hermite interpolation)
    var stream_ring: AudioPcmRing
    var stream_frac: Float64
    var stream_hist_l: StaticTuple[Float32, 4]
    var stream_hist_r: StaticTuple[Float32, 4]
    var stream_primed: Bool
    var stream_underruns: UInt32

    # Gain, constant-power pan, and 5 ms anti-click envelope
    var gain: Float64
    var pan: Float64
    var gain_l: Float64
    var gain_r: Float64
    var env_val: Float64
    var env_step: Float64  # > 0 fade-in, < 0 fade-out, 0 steady

    def __init__(out self):
        self.state = VOICE_STATE_IDLE
        self.src_kind = VOICE_SRC_CLIP
        self.voice_id = 0
        self.bus_id = 0
        self.priority = 0
        self.age_blocks = 0
        self.start_delay = 0
        self.stop_delay = -1
        self.clip = AudioClipDesc.empty()
        self.pos_frames = 0.0
        self.pitch_ratio = 1.0
        self.stream_ring = AudioPcmRing()
        self.stream_frac = 0.0
        self.stream_hist_l = StaticTuple[Float32, 4](fill=Float32(0.0))
        self.stream_hist_r = StaticTuple[Float32, 4](fill=Float32(0.0))
        self.stream_primed = False
        self.stream_underruns = 0
        self.gain = 1.0
        self.pan = 0.0
        self.gain_l = 0.7071067811865476
        self.gain_r = 0.7071067811865476
        self.env_val = 0.0
        self.env_step = 0.0

    @always_inline
    def update_pan_gains(mut self):
        var p = self.pan
        if p < -1.0:
            p = -1.0
        elif p > 1.0:
            p = 1.0
        var theta = (p + 1.0) * QUARTER_PI_F64
        self.gain_l = cos(theta) * self.gain
        self.gain_r = sin(theta) * self.gain

    @always_inline
    def begin_release(mut self, fade_samples: Int):
        var fs = fade_samples if fade_samples > 1 else 1
        self.state = VOICE_STATE_RELEASING
        self.env_step = -self.env_val / Float64(fs) if self.env_val > 0.0 else -1.0
        self.stop_delay = -1

    @always_inline
    def _sample_clip_stereo(self, idx: Int, mut out_l: Float64, mut out_r: Float64):
        var n = self.clip.num_frames
        if n <= 0 or self.clip.pcm_addr == 0:
            out_l = 0.0
            out_r = 0.0
            return
        var i = idx
        if self.clip.looping:
            i = ((i % n) + n) % n
        else:
            if i < 0:
                i = 0
            elif i >= n:
                i = n - 1
        var ch = self.clip.channels
        var ptr = Pointer[Float32, ImmutAnyOrigin](unsafe_from_address=self.clip.pcm_addr)
        out_l = Float64(ptr[unsafe_offset=i * ch])
        out_r = Float64(ptr[unsafe_offset=i * ch + 1]) if ch >= 2 else out_l

    @always_inline
    def _advance_stream_sample(mut self):
        var nl = Float32(0.0)
        var nr = Float32(0.0)
        if not self.stream_ring.pop_one_frame_stereo(nl, nr):
            self.stream_underruns += 1
        self.stream_hist_l[0] = self.stream_hist_l[1]
        self.stream_hist_l[1] = self.stream_hist_l[2]
        self.stream_hist_l[2] = self.stream_hist_l[3]
        self.stream_hist_l[3] = nl
        self.stream_hist_r[0] = self.stream_hist_r[1]
        self.stream_hist_r[1] = self.stream_hist_r[2]
        self.stream_hist_r[2] = self.stream_hist_r[3]
        self.stream_hist_r[3] = nr

    def render_add_stereo(
        mut self,
        left_addr: Int,
        right_addr: Int,
        num_frames: Int,
        default_fade_samples: Int,
    ):
        """Renders this voice additively into planar stereo buffers (zero allocs, sample-accurate)."""
        if self.state == VOICE_STATE_IDLE or num_frames <= 0:
            return
        var lp = Pointer[Float32, MutUntrackedOrigin](unsafe_from_address=left_addr)
        var rp = Pointer[Float32, MutUntrackedOrigin](unsafe_from_address=right_addr)
        self.age_blocks += 1

        if self.src_kind == VOICE_SRC_STREAM and not self.stream_primed:
            for _ in range(4):
                self._advance_stream_sample()
            self.stream_primed = True

        for i in range(num_frames):
            if self.start_delay > 0:
                self.start_delay -= 1
                continue

            if self.stop_delay == 0 and self.state == VOICE_STATE_PLAYING:
                self.begin_release(default_fade_samples)
            elif self.stop_delay > 0:
                self.stop_delay -= 1

            # Update anti-click envelope
            if self.env_step > 0.0:
                self.env_val += self.env_step
                if self.env_val >= 1.0:
                    self.env_val = 1.0
                    self.env_step = 0.0
            elif self.env_step < 0.0:
                self.env_val += self.env_step
                if self.env_val <= 0.0:
                    self.env_val = 0.0
                    self.env_step = 0.0
                    self.state = VOICE_STATE_IDLE
                    return

            var sl: Float64
            var sr: Float64

            if self.src_kind == VOICE_SRC_CLIP:
                var ipos = Int(self.pos_frames)
                var frac = self.pos_frames - Float64(ipos)
                if not self.clip.looping and ipos >= self.clip.num_frames:
                    self.state = VOICE_STATE_IDLE
                    return
                var l0: Float64 = 0.0
                var r0: Float64 = 0.0
                var l1: Float64 = 0.0
                var r1: Float64 = 0.0
                var l2: Float64 = 0.0
                var r2: Float64 = 0.0
                var l3: Float64 = 0.0
                var r3: Float64 = 0.0
                self._sample_clip_stereo(ipos - 1, l0, r0)
                self._sample_clip_stereo(ipos, l1, r1)
                self._sample_clip_stereo(ipos + 1, l2, r2)
                self._sample_clip_stereo(ipos + 2, l3, r3)
                sl = _hermite4(l0, l1, l2, l3, frac)
                sr = _hermite4(r0, r1, r2, r3, frac)

                self.pos_frames += self.pitch_ratio
                if self.clip.looping and self.clip.num_frames > 0:
                    var nf = Float64(self.clip.num_frames)
                    while self.pos_frames >= nf:
                        self.pos_frames -= nf
                elif not self.clip.looping:
                    # Trigger automatic anti-click release near end of non-looping clip
                    var rem = Float64(self.clip.num_frames) - self.pos_frames
                    if rem <= 0.0:
                        self.state = VOICE_STATE_IDLE
                        return
                    if (
                        self.state == VOICE_STATE_PLAYING
                        and rem < Float64(default_fade_samples) * self.pitch_ratio
                    ):
                        var out_rem = Int(rem / (self.pitch_ratio if self.pitch_ratio > 0.01 else 0.01))
                        self.begin_release(out_rem if out_rem > 1 else 1)
            else:
                # Lock-free streaming voice via AudioPcmRing + 4-pt Hermite resampling
                var frac = self.stream_frac
                sl = _hermite4(
                    Float64(self.stream_hist_l[0]),
                    Float64(self.stream_hist_l[1]),
                    Float64(self.stream_hist_l[2]),
                    Float64(self.stream_hist_l[3]),
                    frac,
                )
                sr = _hermite4(
                    Float64(self.stream_hist_r[0]),
                    Float64(self.stream_hist_r[1]),
                    Float64(self.stream_hist_r[2]),
                    Float64(self.stream_hist_r[3]),
                    frac,
                )
                self.stream_frac += self.pitch_ratio
                while self.stream_frac >= 1.0:
                    self._advance_stream_sample()
                    self.stream_frac -= 1.0

            var eg_l = self.env_val * self.gain_l
            var eg_r = self.env_val * self.gain_r
            lp[unsafe_offset=i] = lp[unsafe_offset=i] + sanitize_f32_scalar(Float32(sl * eg_l))
            rp[unsafe_offset=i] = rp[unsafe_offset=i] + sanitize_f32_scalar(Float32(sr * eg_r))


struct VoicePool(Copyable, Movable, TrivialRegisterPassable):
    """Zero-heap fixed-capacity polyphonic voice pool (`64..256` voices) inside `AudioArena`."""

    var slots_addr: Int
    var max_voices: Int
    var sample_rate: Int
    var fade_samples: Int  # 5 ms anti-click default
    var next_voice_id: Int32
    var stolen_count: UInt32

    def __init__(out self):
        self.slots_addr = 0
        self.max_voices = 0
        self.sample_rate = 48000
        self.fade_samples = 240
        self.next_voice_id = 1
        self.stolen_count = 0

    @staticmethod
    def _slot_bytes() -> Int:
        from std.sys import size_of
        return align_up(size_of[VoiceSlot](), 16)

    @staticmethod
    def required_bytes(max_voices: Int) -> Int:
        if max_voices < MIN_VOICES or max_voices > MAX_VOICES_CAP:
            return 0
        return align_up(max_voices * VoicePool._slot_bytes(), AUDIO_ALIGN) + AUDIO_ALIGN

    def init_in_arena(
        mut self, mut arena: AudioArena, sample_rate: Int, max_voices: Int = 64
    ) -> Int32:
        if sample_rate <= 0 or max_voices < MIN_VOICES or max_voices > MAX_VOICES_CAP:
            return PHX_AUD_ERR_INVALID
        var stride = VoicePool._slot_bytes()
        var addr = arena.alloc_bytes(max_voices * stride, AUDIO_ALIGN, True)
        if addr == 0:
            return PHX_AUD_ERR_OOM
        self.slots_addr = addr
        self.max_voices = max_voices
        self.sample_rate = sample_rate
        self.fade_samples = (sample_rate * 5) // 1000
        if self.fade_samples < 8:
            self.fade_samples = 8
        self.next_voice_id = 1
        self.stolen_count = 0
        for i in range(max_voices):
            self._slot_ptr(i)[] = VoiceSlot()
        return PHX_AUD_OK

    @always_inline
    def _slot_ptr(self, idx: Int) -> Pointer[VoiceSlot, MutUntrackedOrigin]:
        return Pointer[VoiceSlot, MutUntrackedOrigin](
            unsafe_from_address=self.slots_addr + idx * VoicePool._slot_bytes()
        )

    def active_count(self) -> Int:
        var cnt = 0
        for i in range(self.max_voices):
            if self._slot_ptr(i)[].state != VOICE_STATE_IDLE:
                cnt += 1
        return cnt

    def _acquire_slot(mut self, priority: Int32) -> Int:
        # 1. Prefer any IDLE slot
        for i in range(self.max_voices):
            if self._slot_ptr(i)[].state == VOICE_STATE_IDLE:
                return i

        # 2. Voice stealing: lowest priority -> releasing -> quietest/oldest
        var best_idx = -1
        var best_score: Float64 = 1e30
        for i in range(self.max_voices):
            var v = self._slot_ptr(i)[]
            if v.priority > priority:
                continue
            var state_bias: Float64 = 0.0 if v.state == VOICE_STATE_RELEASING else 1000.0
            var prio_bias = Float64(v.priority) * 10000.0
            var level_bias = v.env_val * v.gain * 100.0
            var age_bonus = Float64(v.age_blocks) * 0.01
            var score = prio_bias + state_bias + level_bias - age_bonus
            if score < best_score:
                best_score = score
                best_idx = i

        if best_idx >= 0:
            self.stolen_count += 1
        return best_idx

    def start_clip(
        mut self,
        clip: AudioClipDesc,
        bus_id: Int32 = 0,
        gain: Float64 = 1.0,
        pan: Float64 = 0.0,
        pitch: Float64 = 1.0,
        sample_offset: Int32 = 0,
        priority: Int32 = 0,
        explicit_voice_id: Int32 = 0,
    ) -> Int32:
        """Spawns a RAM clip voice with sample-accurate offset and 5 ms anti-click fade-in."""
        if self.slots_addr == 0 or clip.pcm_addr == 0 or clip.num_frames <= 0:
            return PHX_AUD_ERR_INVALID
        var idx = self._acquire_slot(priority)
        if idx < 0:
            return PHX_AUD_ERR_CAPACITY

        var vid = explicit_voice_id if explicit_voice_id > 0 else self.next_voice_id
        self.next_voice_id += 1
        if self.next_voice_id <= 0:
            self.next_voice_id = 1

        var p_ratio = (Float64(clip.sample_rate) / Float64(self.sample_rate)) * (
            pitch if pitch > 0.01 else 0.01
        )
        if p_ratio > 16.0:
            p_ratio = 16.0

        var v = VoiceSlot()
        v.state = VOICE_STATE_PLAYING
        v.src_kind = VOICE_SRC_CLIP
        v.voice_id = vid
        v.bus_id = bus_id
        v.priority = priority
        v.start_delay = sample_offset if sample_offset > 0 else 0
        v.stop_delay = -1
        v.clip = clip
        v.pos_frames = 0.0
        v.pitch_ratio = p_ratio
        v.gain = gain if gain >= 0.0 else 0.0
        v.pan = pan
        v.update_pan_gains()
        v.env_val = 0.0
        v.env_step = 1.0 / Float64(self.fade_samples)
        self._slot_ptr(idx)[] = v
        return vid

    def start_stream(
        mut self,
        ring: AudioPcmRing,
        src_sample_rate: Int,
        bus_id: Int32 = 0,
        gain: Float64 = 1.0,
        pan: Float64 = 0.0,
        pitch: Float64 = 1.0,
        sample_offset: Int32 = 0,
        priority: Int32 = 1,
        explicit_voice_id: Int32 = 0,
    ) -> Int32:
        """Spawns a lock-free streaming voice fed asynchronously through `AudioPcmRing`."""
        if self.slots_addr == 0 or not ring.is_initialized() or src_sample_rate <= 0:
            return PHX_AUD_ERR_INVALID
        var idx = self._acquire_slot(priority)
        if idx < 0:
            return PHX_AUD_ERR_CAPACITY

        var vid = explicit_voice_id if explicit_voice_id > 0 else self.next_voice_id
        self.next_voice_id += 1
        if self.next_voice_id <= 0:
            self.next_voice_id = 1

        var p_ratio = (Float64(src_sample_rate) / Float64(self.sample_rate)) * (
            pitch if pitch > 0.01 else 0.01
        )
        if p_ratio > 16.0:
            p_ratio = 16.0

        var v = VoiceSlot()
        v.state = VOICE_STATE_PLAYING
        v.src_kind = VOICE_SRC_STREAM
        v.voice_id = vid
        v.bus_id = bus_id
        v.priority = priority
        v.start_delay = sample_offset if sample_offset > 0 else 0
        v.stop_delay = -1
        v.stream_ring = ring
        v.pitch_ratio = p_ratio
        v.gain = gain if gain >= 0.0 else 0.0
        v.pan = pan
        v.update_pan_gains()
        v.env_val = 0.0
        v.env_step = 1.0 / Float64(self.fade_samples)
        self._slot_ptr(idx)[] = v
        return vid

    def stop_voice(
        mut self, voice_id: Int32, sample_offset: Int32 = 0, fade_ms: Float64 = 5.0
    ):
        var fade_n = Int(Float64(self.sample_rate) * fade_ms * 0.001)
        if fade_n < 1:
            fade_n = 1
        for i in range(self.max_voices):
            var p = self._slot_ptr(i)
            if p[].state == VOICE_STATE_PLAYING and p[].voice_id == voice_id:
                if sample_offset <= 0:
                    p[].begin_release(fade_n)
                else:
                    p[].stop_delay = sample_offset

    def set_voice_gain_pan(mut self, voice_id: Int32, gain: Float64, pan: Float64):
        for i in range(self.max_voices):
            var p = self._slot_ptr(i)
            if p[].state != VOICE_STATE_IDLE and p[].voice_id == voice_id:
                p[].gain = gain if gain >= 0.0 else 0.0
                p[].pan = pan
                p[].update_pan_gains()

    def set_voice_pitch(mut self, voice_id: Int32, pitch: Float64):
        var p_clamped = pitch if pitch > 0.01 else 0.01
        if p_clamped > 16.0:
            p_clamped = 16.0
        for i in range(self.max_voices):
            var p = self._slot_ptr(i)
            if p[].state != VOICE_STATE_IDLE and p[].voice_id == voice_id:
                var src_sr = (
                    p[].clip.sample_rate
                    if p[].src_kind == VOICE_SRC_CLIP
                    else self.sample_rate
                )
                p[].pitch_ratio = (Float64(src_sr) / Float64(self.sample_rate)) * p_clamped

    def render_bus(
        mut self,
        bus_id: Int32,
        left_addr: Int,
        right_addr: Int,
        num_frames: Int,
    ):
        """Renders all voices assigned to `bus_id` additively into planar stereo buffers."""
        for i in range(self.max_voices):
            var p = self._slot_ptr(i)
            if p[].state != VOICE_STATE_IDLE and p[].bus_id == bus_id:
                p[].render_add_stereo(left_addr, right_addr, num_frames, self.fade_samples)
