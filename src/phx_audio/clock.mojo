"""Freestanding Zero-Heap Sample-Accurate Musical Clock & 32-Byte POD AudioEvent Protocol.

Designed for DAW sequencers, live MIDI routing, and sample-accurate parameter automation inside
real-time audio callbacks (zero heap, zero raises, zero locks).
"""

from std.math import floor
from .arena import (
    AUDIO_ALIGN,
    AudioArena,
    PHX_AUD_ERR_CAPACITY,
    PHX_AUD_ERR_INVALID,
    PHX_AUD_ERR_OOM,
    PHX_AUD_OK,
    align_up,
)

# Sample-accurate AudioEvent opcodes
comptime EV_NOP: Int32 = 0
comptime EV_NOTE_ON: Int32 = 1         # channel, key_or_cc=midi_note, value0=velocity[0..1], value1=detune_cents
comptime EV_NOTE_OFF: Int32 = 2        # channel, key_or_cc=midi_note, value0=release_vel
comptime EV_PITCH_BEND: Int32 = 3      # channel, value0=semitones (e.g. -2..+2)
comptime EV_CC: Int32 = 4              # channel, key_or_cc=cc_num, value0=norm_val[0..1]
comptime EV_PARAM_RAMP: Int32 = 5      # target_node, key_or_cc=param_id, value0=target_val, ramp_samples
comptime EV_TRANSPORT_PLAY: Int32 = 6
comptime EV_TRANSPORT_STOP: Int32 = 7
comptime EV_TRANSPORT_SEEK: Int32 = 8  # value0=beat_pos (or aux_u32=sample_pos_lo)


@fieldwise_init
struct AudioEvent(Copyable, Movable, TrivialRegisterPassable):
    """Strict 32-byte POD sample-accurate DAW/MIDI/automation event (0 heap, C ABI aligned)."""

    var kind: Int32          # 4 B  (offset 0)
    var sample_offset: Int32 # 4 B  (offset 4)  — exact frame within current audio block [0..block-1]
    var channel: Int16       # 2 B  (offset 8)  — MIDI channel [0..15]
    var key_or_cc: Int16     # 2 B  (offset 10) — MIDI note [0..127], CC#, or param id
    var target_node: Int32   # 4 B  (offset 12) — DAG node id (-1 = broadcast)
    var value0: Float32      # 4 B  (offset 16) — velocity / CC / target value / bend
    var value1: Float32      # 4 B  (offset 20) — detune / secondary param
    var ramp_samples: Int32  # 4 B  (offset 24) — ramp duration for EV_PARAM_RAMP
    var aux_u32: UInt32      # 4 B  (offset 28) — flags / sample seek pos

    @staticmethod
    def nop() -> Self:
        return Self(EV_NOP, 0, 0, 0, -1, Float32(0.0), Float32(0.0), 0, 0)

    @staticmethod
    def note_on(
        sample_offset: Int32,
        channel: Int16,
        midi_note: Int16,
        velocity: Float32,
        target_node: Int32 = -1,
    ) -> Self:
        return Self(EV_NOTE_ON, sample_offset, channel, midi_note, target_node, velocity, Float32(0.0), 0, 0)

    @staticmethod
    def note_off(
        sample_offset: Int32,
        channel: Int16,
        midi_note: Int16,
        target_node: Int32 = -1,
    ) -> Self:
        return Self(EV_NOTE_OFF, sample_offset, channel, midi_note, target_node, Float32(0.0), Float32(0.0), 0, 0)

    @staticmethod
    def pitch_bend(
        sample_offset: Int32,
        channel: Int16,
        semitones: Float32,
        target_node: Int32 = -1,
    ) -> Self:
        return Self(EV_PITCH_BEND, sample_offset, channel, 0, target_node, semitones, Float32(0.0), 0, 0)

    @staticmethod
    def cc(
        sample_offset: Int32,
        channel: Int16,
        cc_num: Int16,
        value: Float32,
        target_node: Int32 = -1,
    ) -> Self:
        return Self(EV_CC, sample_offset, channel, cc_num, target_node, value, Float32(0.0), 0, 0)

    @staticmethod
    def param_ramp(
        sample_offset: Int32,
        target_node: Int32,
        param_id: Int16,
        target_val: Float32,
        ramp_samples: Int32,
    ) -> Self:
        return Self(EV_PARAM_RAMP, sample_offset, 0, param_id, target_node, target_val, Float32(0.0), ramp_samples, 0)


struct EventBlockBuffer(Copyable, Movable, TrivialRegisterPassable):
    """Arena-backed sorted per-block event list (`AudioEvent` 32B slots, zero heap)."""

    var events_addr: Int
    var capacity: Int
    var count: Int

    def __init__(out self):
        self.events_addr = 0
        self.capacity = 0
        self.count = 0

    @staticmethod
    def required_bytes(capacity: Int) -> Int:
        if capacity <= 0:
            return 0
        return align_up(capacity * 32, AUDIO_ALIGN) + AUDIO_ALIGN

    def init_in_arena(mut self, mut arena: AudioArena, capacity: Int = 256) -> Int32:
        if capacity <= 0:
            return PHX_AUD_ERR_INVALID
        var addr = arena.alloc_bytes(capacity * 32, AUDIO_ALIGN, True)
        if addr == 0:
            return PHX_AUD_ERR_OOM
        self.events_addr = addr
        self.capacity = capacity
        self.count = 0
        return PHX_AUD_OK

    @always_inline
    def clear(mut self):
        self.count = 0

    def push(mut self, ev: AudioEvent) -> Int32:
        if self.events_addr == 0 or self.count >= self.capacity:
            return PHX_AUD_ERR_CAPACITY
        var p = Pointer[AudioEvent, MutUntrackedOrigin](unsafe_from_address=self.events_addr)
        # Keep events sorted by sample_offset (stable insertion sort — fast for small block queues).
        var idx = self.count
        while idx > 0 and p[unsafe_offset=idx - 1].sample_offset > ev.sample_offset:
            p[unsafe_offset=idx] = p[unsafe_offset=idx - 1]
            idx -= 1
        p[unsafe_offset=idx] = ev
        self.count += 1
        return PHX_AUD_OK

    @always_inline
    def get(self, idx: Int) -> AudioEvent:
        var p = Pointer[AudioEvent, ImmutAnyOrigin](unsafe_from_address=self.events_addr)
        return p[unsafe_offset=idx]


@fieldwise_init
struct BlockTransportSlice(Copyable, Movable, TrivialRegisterPassable):
    """Describes the exact transport coverage of a single audio block (handles mid-block loop wrap)."""

    var start_sample: Int64
    var frames_before_wrap: Int32
    var wrapped: Bool
    var wrap_target_sample: Int64
    var frames_after_wrap: Int32


struct MusicalClock(Copyable, Movable, TrivialRegisterPassable):
    """Sample-accurate DAW transport & musical timeline (BPM, time sig, PPQ, sample-accurate loop)."""

    var sample_rate: Int
    var bpm: Float64
    var time_sig_num: Int32
    var time_sig_den: Int32
    var ppq: Int32
    var playing: Bool
    var sample_pos: Int64
    var loop_enabled: Bool
    var loop_start_sample: Int64
    var loop_end_sample: Int64

    def __init__(
        out self,
        sample_rate: Int = 48000,
        bpm: Float64 = 120.0,
        time_sig_num: Int32 = 4,
        time_sig_den: Int32 = 4,
        ppq: Int32 = 960,
    ):
        self.sample_rate = sample_rate if sample_rate > 0 else 48000
        self.bpm = bpm if bpm >= 20.0 else 20.0
        self.time_sig_num = time_sig_num if time_sig_num > 0 else 4
        self.time_sig_den = time_sig_den if time_sig_den > 0 else 4
        self.ppq = ppq if ppq > 0 else 960
        self.playing = False
        self.sample_pos = 0
        self.loop_enabled = False
        self.loop_start_sample = 0
        self.loop_end_sample = 0

    def set_bpm(mut self, bpm: Float64):
        var b = bpm
        if b < 20.0:
            b = 20.0
        elif b > 400.0:
            b = 400.0
        self.bpm = b

    def set_loop_samples(mut self, start_sample: Int64, end_sample: Int64, enabled: Bool = True):
        if end_sample > start_sample and start_sample >= 0:
            self.loop_start_sample = start_sample
            self.loop_end_sample = end_sample
            self.loop_enabled = enabled
        else:
            self.loop_enabled = False

    def set_loop_beats(mut self, start_beat: Float64, end_beat: Float64, enabled: Bool = True):
        var s0 = self.beats_to_samples(start_beat)
        var s1 = self.beats_to_samples(end_beat)
        self.set_loop_samples(s0, s1, enabled)

    @always_inline
    def samples_per_beat(self) -> Float64:
        return Float64(self.sample_rate) * 60.0 / self.bpm

    @always_inline
    def samples_to_beats(self, samples: Int64) -> Float64:
        return Float64(samples) / self.samples_per_beat()

    @always_inline
    def beats_to_samples(self, beats: Float64) -> Int64:
        return Int64(floor(beats * self.samples_per_beat() + 0.5))

    @always_inline
    def current_beat(self) -> Float64:
        return self.samples_to_beats(self.sample_pos)

    @always_inline
    def current_tick(self) -> Int64:
        return Int64(floor(self.current_beat() * Float64(self.ppq) + 1e-9))

    @always_inline
    def current_bar(self) -> Int64:
        var beats_per_bar = Float64(self.time_sig_num) * (4.0 / Float64(self.time_sig_den))
        return Int64(floor(self.current_beat() / beats_per_bar))

    def apply_event(mut self, ev: AudioEvent):
        if ev.kind == EV_TRANSPORT_PLAY:
            self.playing = True
        elif ev.kind == EV_TRANSPORT_STOP:
            self.playing = False
        elif ev.kind == EV_TRANSPORT_SEEK:
            if ev.aux_u32 > 0:
                self.sample_pos = Int64(ev.aux_u32)
            else:
                self.sample_pos = self.beats_to_samples(Float64(ev.value0))

    def advance_block(mut self, block_frames: Int) -> BlockTransportSlice:
        """Advances timeline by `block_frames`, splitting exactly on sample-accurate loop boundary."""
        var start = self.sample_pos
        if not self.playing or block_frames <= 0:
            return BlockTransportSlice(start, Int32(block_frames), False, start, 0)

        var n64 = Int64(block_frames)
        if self.loop_enabled and self.loop_end_sample > self.loop_start_sample:
            var loop_len = self.loop_end_sample - self.loop_start_sample
            if start < self.loop_end_sample and (start + n64) >= self.loop_end_sample:
                var before = Int32(self.loop_end_sample - start)
                var after_total = n64 - Int64(before)
                var rem = after_total % loop_len
                self.sample_pos = self.loop_start_sample + rem
                return BlockTransportSlice(
                    start,
                    before,
                    True,
                    self.loop_start_sample,
                    Int32(after_total),
                )
        self.sample_pos = start + n64
        return BlockTransportSlice(start, Int32(block_frames), False, self.sample_pos, 0)
