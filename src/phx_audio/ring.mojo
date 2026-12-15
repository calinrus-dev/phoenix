"""Freestanding 64B cache-line-aligned Lock-Free / Wait-Free SPSC Ring Buffers.

Binary-compatible with C11 `PhxAudioSpscHeader` in `pal/phx_audio_abi.h`:
  - Cache line 0 (offset 0):   `write_idx: Atomic[UInt32]` (producer-owned)
  - Cache line 1 (offset 64):  `read_idx:  Atomic[UInt32]` (consumer-owned)
  - Offset 128+:               64B-aligned payload ring (`capacity * slot_bytes`)

Strictly zero-heap, zero-mutex, zero-syscall, wait-free SPSC using Acquire/Release ordering.
"""

from std.atomic import Atomic, Ordering
from .arena import (
    AUDIO_ALIGN,
    AudioArena,
    PHX_AUD_ERR_EMPTY,
    PHX_AUD_ERR_FULL,
    PHX_AUD_ERR_INVALID,
    PHX_AUD_ERR_NOT_READY,
    PHX_AUD_ERR_OOM,
    PHX_AUD_OK,
    align_up,
)

comptime SPSC_HEADER_BYTES: Int = 128  # 64B write cache line + 64B read cache line
comptime SPSC_WRITE_OFF: Int = 0
comptime SPSC_READ_OFF: Int = 64

# AudioCmd opcodes (control thread -> RT audio thread)
comptime CMD_NOP: Int32 = 0
comptime CMD_VOICE_PLAY_CLIP: Int32 = 1  # voice_id, bus_id, sample_offset, p0=gain, p1=pan, p2=pitch, p3=priority
comptime CMD_VOICE_STOP: Int32 = 2       # voice_id, sample_offset, p0=fade_ms
comptime CMD_VOICE_SET_GAIN_PAN: Int32 = 3  # voice_id, p0=gain, p1=pan
comptime CMD_VOICE_SET_PITCH: Int32 = 4  # voice_id, p0=pitch_ratio
comptime CMD_BUS_SET_GAIN_PAN: Int32 = 5 # bus_id, p0=gain_lin, p1=pan
comptime CMD_BUS_SET_MUTE_SOLO: Int32 = 6  # bus_id, p0=mute(0/1), p1=solo(0/1)
comptime CMD_BUS_SET_SEND: Int32 = 7     # bus_id (src), voice_id (dst_bus), p0=send_gain
comptime CMD_BUS_SET_EQ_BAND: Int32 = 8  # bus_id, voice_id (band 0..2), p0=freq, p1=gain_db, p2=q
comptime CMD_MASTER_CEILING: Int32 = 9   # p0=ceiling_dbtp
comptime CMD_VOICE_PLAY_STREAM: Int32 = 10  # voice_id, bus_id, sample_offset, p0=gain, p1=pan, p2=pitch, p3=priority


@always_inline
def _is_pow2(n: Int) -> Bool:
    return n > 0 and (n & (n - 1)) == 0


@always_inline
def _next_pow2(n: Int) -> Int:
    var p = 1
    while p < n:
        p <<= 1
    return p


@fieldwise_init
struct AudioCmd(Copyable, Movable, TrivialRegisterPassable):
    """Fixed 32-byte POD command passed lock-free from control thread to RT audio thread."""

    var kind: Int32
    var voice_id: Int32
    var bus_id: Int32
    var sample_offset: Int32
    var p0: Float32
    var p1: Float32
    var p2: Float32
    var p3: Float32

    @staticmethod
    def nop() -> Self:
        return Self(CMD_NOP, 0, 0, 0, Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0))


@fieldwise_init
struct AudioMeterSnapshot(Copyable, Movable, TrivialRegisterPassable):
    """Fixed 64-byte POD telemetry packet published lock-free from RT thread to UI/control thread."""

    var peak_l: Float32
    var peak_r: Float32
    var rms_l: Float32
    var rms_r: Float32
    var momentary_lufs: Float32
    var short_term_lufs: Float32
    var integrated_lufs: Float32
    var true_peak_dbtp: Float32
    var cpu_load_pct: Float32
    var active_voices: Int32
    var xruns: UInt32
    var sample_rate: UInt32
    var frames_rendered: UInt64
    var reserved: UInt64

    @staticmethod
    def empty() -> Self:
        return Self(
            Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0),
            Float32(-120.0), Float32(-120.0), Float32(-120.0), Float32(-120.0),
            Float32(0.0), 0, 0, 0, 0, 0,
        )


@always_inline
def _load_write_relaxed(base: Int) -> UInt32:
    var p = Pointer[Atomic[UInt32], MutUntrackedOrigin](unsafe_from_address=base + SPSC_WRITE_OFF)
    return p[].load[ordering=Ordering.RELAXED]()


@always_inline
def _load_write_acquire(base: Int) -> UInt32:
    var p = Pointer[Atomic[UInt32], MutUntrackedOrigin](unsafe_from_address=base + SPSC_WRITE_OFF)
    return p[].load[ordering=Ordering.ACQUIRE]()


@always_inline
def _store_write_release(base: Int, val: UInt32):
    var p = Pointer[Atomic[UInt32], MutUntrackedOrigin](unsafe_from_address=base + SPSC_WRITE_OFF)
    p[].store[ordering=Ordering.RELEASE](val)


@always_inline
def _load_read_relaxed(base: Int) -> UInt32:
    var p = Pointer[Atomic[UInt32], MutUntrackedOrigin](unsafe_from_address=base + SPSC_READ_OFF)
    return p[].load[ordering=Ordering.RELAXED]()


@always_inline
def _load_read_acquire(base: Int) -> UInt32:
    var p = Pointer[Atomic[UInt32], MutUntrackedOrigin](unsafe_from_address=base + SPSC_READ_OFF)
    return p[].load[ordering=Ordering.ACQUIRE]()


@always_inline
def _store_read_release(base: Int, val: UInt32):
    var p = Pointer[Atomic[UInt32], MutUntrackedOrigin](unsafe_from_address=base + SPSC_READ_OFF)
    p[].store[ordering=Ordering.RELEASE](val)


struct AudioCmdRing(Copyable, Movable, TrivialRegisterPassable):
    """Wait-free 64B-aligned SPSC ring buffer for `AudioCmd` (32 B slots, control -> RT)."""

    var base_addr: Int
    var capacity: UInt32
    var mask: UInt32

    def __init__(out self):
        self.base_addr = 0
        self.capacity = 0
        self.mask = 0

    @staticmethod
    def required_bytes(min_slots: Int) -> Int:
        var cap = _next_pow2(min_slots if min_slots >= 4 else 4)
        return SPSC_HEADER_BYTES + align_up(cap * 32, AUDIO_ALIGN) + AUDIO_ALIGN

    def init_in_arena(mut self, mut arena: AudioArena, min_slots: Int = 256) -> Int32:
        if min_slots <= 0:
            return PHX_AUD_ERR_INVALID
        var cap = _next_pow2(min_slots if min_slots >= 4 else 4)
        var total = SPSC_HEADER_BYTES + align_up(cap * 32, AUDIO_ALIGN)
        var addr = arena.alloc_bytes(total, AUDIO_ALIGN, True)
        if addr == 0:
            return PHX_AUD_ERR_OOM
        self.base_addr = addr
        self.capacity = UInt32(cap)
        self.mask = UInt32(cap - 1)
        return PHX_AUD_OK

    def attach_external(mut self, base_addr: Int, capacity_pow2: Int) -> Int32:
        if base_addr == 0 or not _is_pow2(capacity_pow2):
            return PHX_AUD_ERR_INVALID
        self.base_addr = base_addr
        self.capacity = UInt32(capacity_pow2)
        self.mask = UInt32(capacity_pow2 - 1)
        return PHX_AUD_OK

    @always_inline
    def is_initialized(self) -> Bool:
        return self.base_addr != 0 and self.capacity > 0

    @always_inline
    def available_read(self) -> Int:
        if not self.is_initialized():
            return 0
        var w = _load_write_acquire(self.base_addr)
        var r = _load_read_relaxed(self.base_addr)
        return Int(w - r)

    def try_push(self, cmd: AudioCmd) -> Int32:
        if not self.is_initialized():
            return PHX_AUD_ERR_NOT_READY
        var w = _load_write_relaxed(self.base_addr)
        var r = _load_read_acquire(self.base_addr)
        if (w - r) >= self.capacity:
            return PHX_AUD_ERR_FULL
        var slot_idx = Int(w & self.mask)
        var p = Pointer[AudioCmd, MutUntrackedOrigin](
            unsafe_from_address=self.base_addr + SPSC_HEADER_BYTES
        )
        p[unsafe_offset=slot_idx] = cmd
        _store_write_release(self.base_addr, w + 1)
        return PHX_AUD_OK

    def try_pop(self, mut out_cmd: AudioCmd) -> Int32:
        if not self.is_initialized():
            return PHX_AUD_ERR_NOT_READY
        var r = _load_read_relaxed(self.base_addr)
        var w = _load_write_acquire(self.base_addr)
        if w == r:
            return PHX_AUD_ERR_EMPTY
        var slot_idx = Int(r & self.mask)
        var p = Pointer[AudioCmd, ImmutAnyOrigin](
            unsafe_from_address=self.base_addr + SPSC_HEADER_BYTES
        )
        out_cmd = p[unsafe_offset=slot_idx]
        _store_read_release(self.base_addr, r + 1)
        return PHX_AUD_OK


struct AudioMeterRing(Copyable, Movable, TrivialRegisterPassable):
    """Wait-free 64B-aligned SPSC ring buffer for `AudioMeterSnapshot` (64 B slots, RT -> UI)."""

    var base_addr: Int
    var capacity: UInt32
    var mask: UInt32

    def __init__(out self):
        self.base_addr = 0
        self.capacity = 0
        self.mask = 0

    @staticmethod
    def required_bytes(min_slots: Int = 64) -> Int:
        var cap = _next_pow2(min_slots if min_slots >= 4 else 4)
        return SPSC_HEADER_BYTES + align_up(cap * 64, AUDIO_ALIGN) + AUDIO_ALIGN

    def init_in_arena(mut self, mut arena: AudioArena, min_slots: Int = 64) -> Int32:
        if min_slots <= 0:
            return PHX_AUD_ERR_INVALID
        var cap = _next_pow2(min_slots if min_slots >= 4 else 4)
        var total = SPSC_HEADER_BYTES + align_up(cap * 64, AUDIO_ALIGN)
        var addr = arena.alloc_bytes(total, AUDIO_ALIGN, True)
        if addr == 0:
            return PHX_AUD_ERR_OOM
        self.base_addr = addr
        self.capacity = UInt32(cap)
        self.mask = UInt32(cap - 1)
        return PHX_AUD_OK

    @always_inline
    def is_initialized(self) -> Bool:
        return self.base_addr != 0 and self.capacity > 0

    def try_push(self, snap: AudioMeterSnapshot) -> Int32:
        if not self.is_initialized():
            return PHX_AUD_ERR_NOT_READY
        var w = _load_write_relaxed(self.base_addr)
        var r = _load_read_acquire(self.base_addr)
        if (w - r) >= self.capacity:
            return PHX_AUD_ERR_FULL
        var slot_idx = Int(w & self.mask)
        var p = Pointer[AudioMeterSnapshot, MutUntrackedOrigin](
            unsafe_from_address=self.base_addr + SPSC_HEADER_BYTES
        )
        p[unsafe_offset=slot_idx] = snap
        _store_write_release(self.base_addr, w + 1)
        return PHX_AUD_OK

    def try_pop(self, mut out_snap: AudioMeterSnapshot) -> Int32:
        if not self.is_initialized():
            return PHX_AUD_ERR_NOT_READY
        var r = _load_read_relaxed(self.base_addr)
        var w = _load_write_acquire(self.base_addr)
        if w == r:
            return PHX_AUD_ERR_EMPTY
        var slot_idx = Int(r & self.mask)
        var p = Pointer[AudioMeterSnapshot, ImmutAnyOrigin](
            unsafe_from_address=self.base_addr + SPSC_HEADER_BYTES
        )
        out_snap = p[unsafe_offset=slot_idx]
        _store_read_release(self.base_addr, r + 1)
        return PHX_AUD_OK


struct AudioPcmRing(Copyable, Movable, TrivialRegisterPassable):
    """Wait-free 64B-aligned SPSC ring buffer for streaming Float32 PCM frames (async reader -> RT voice).

    Binary layout matches `PhxAudioSpscRing` in `pal/phx_audio_abi.h` so C11 async decoders
    (WAV / Opus / FLAC) can stream directly into Mojo RT voices with zero locks.
    """

    var base_addr: Int
    var capacity_frames: UInt32
    var mask: UInt32
    var channels: Int

    def __init__(out self):
        self.base_addr = 0
        self.capacity_frames = 0
        self.mask = 0
        self.channels = 0

    @staticmethod
    def required_bytes(min_frames: Int, channels: Int) -> Int:
        if channels <= 0 or channels > 8:
            return 0
        var cap = _next_pow2(min_frames if min_frames >= 64 else 64)
        return SPSC_HEADER_BYTES + align_up(cap * channels * 4, AUDIO_ALIGN) + AUDIO_ALIGN

    def init_in_arena(
        mut self, mut arena: AudioArena, min_frames: Int, channels: Int
    ) -> Int32:
        if min_frames <= 0 or channels <= 0 or channels > 8:
            return PHX_AUD_ERR_INVALID
        var cap = _next_pow2(min_frames if min_frames >= 64 else 64)
        var total = SPSC_HEADER_BYTES + align_up(cap * channels * 4, AUDIO_ALIGN)
        var addr = arena.alloc_bytes(total, AUDIO_ALIGN, True)
        if addr == 0:
            return PHX_AUD_ERR_OOM
        self.base_addr = addr
        self.capacity_frames = UInt32(cap)
        self.mask = UInt32(cap - 1)
        self.channels = channels
        return PHX_AUD_OK

    def attach_external(
        mut self, base_addr: Int, capacity_frames_pow2: Int, channels: Int
    ) -> Int32:
        if base_addr == 0 or not _is_pow2(capacity_frames_pow2) or channels <= 0 or channels > 8:
            return PHX_AUD_ERR_INVALID
        self.base_addr = base_addr
        self.capacity_frames = UInt32(capacity_frames_pow2)
        self.mask = UInt32(capacity_frames_pow2 - 1)
        self.channels = channels
        return PHX_AUD_OK

    @always_inline
    def is_initialized(self) -> Bool:
        return self.base_addr != 0 and self.capacity_frames > 0

    @always_inline
    def available_read_frames(self) -> Int:
        if not self.is_initialized():
            return 0
        return Int(_load_write_acquire(self.base_addr) - _load_read_relaxed(self.base_addr))

    @always_inline
    def available_write_frames(self) -> Int:
        if not self.is_initialized():
            return 0
        var used = _load_write_relaxed(self.base_addr) - _load_read_acquire(self.base_addr)
        return Int(self.capacity_frames - used)

    def push_interleaved(self, src_addr: Int, num_frames: Int) -> Int:
        """Producer: pushes up to `num_frames` interleaved Float32 frames. Returns frames written."""
        if not self.is_initialized() or src_addr == 0 or num_frames <= 0:
            return 0
        var w = _load_write_relaxed(self.base_addr)
        var r = _load_read_acquire(self.base_addr)
        var free = Int(self.capacity_frames - (w - r))
        var to_write = num_frames if num_frames <= free else free
        if to_write <= 0:
            return 0

        var ch = self.channels
        var src = Pointer[Float32, ImmutAnyOrigin](unsafe_from_address=src_addr)
        var dst = Pointer[Float32, MutUntrackedOrigin](
            unsafe_from_address=self.base_addr + SPSC_HEADER_BYTES
        )
        for i in range(to_write):
            var slot = Int((w + UInt32(i)) & self.mask) * ch
            var s_off = i * ch
            for c in range(ch):
                dst[unsafe_offset=slot + c] = src[unsafe_offset=s_off + c]
        _store_write_release(self.base_addr, w + UInt32(to_write))
        return to_write

    def pop_interleaved(self, dst_addr: Int, max_frames: Int) -> Int:
        """Consumer (RT thread): pops up to `max_frames` interleaved Float32 frames lock-free."""
        if not self.is_initialized() or dst_addr == 0 or max_frames <= 0:
            return 0
        var r = _load_read_relaxed(self.base_addr)
        var w = _load_write_acquire(self.base_addr)
        var avail = Int(w - r)
        var to_read = max_frames if max_frames <= avail else avail
        if to_read <= 0:
            return 0

        var ch = self.channels
        var src = Pointer[Float32, ImmutAnyOrigin](
            unsafe_from_address=self.base_addr + SPSC_HEADER_BYTES
        )
        var dst = Pointer[Float32, MutUntrackedOrigin](unsafe_from_address=dst_addr)
        for i in range(to_read):
            var slot = Int((r + UInt32(i)) & self.mask) * ch
            var d_off = i * ch
            for c in range(ch):
                dst[unsafe_offset=d_off + c] = src[unsafe_offset=slot + c]
        _store_read_release(self.base_addr, r + UInt32(to_read))
        return to_read

    def pop_one_frame_stereo(self, mut out_l: Float32, mut out_r: Float32) -> Bool:
        """Wait-free single-frame pop for RT streaming voices (mono duplicated to L/R)."""
        if not self.is_initialized():
            out_l = Float32(0.0)
            out_r = Float32(0.0)
            return False
        var r = _load_read_relaxed(self.base_addr)
        var w = _load_write_acquire(self.base_addr)
        if w == r:
            out_l = Float32(0.0)
            out_r = Float32(0.0)
            return False
        var ch = self.channels
        var slot = Int(r & self.mask) * ch
        var src = Pointer[Float32, ImmutAnyOrigin](
            unsafe_from_address=self.base_addr + SPSC_HEADER_BYTES
        )
        out_l = src[unsafe_offset=slot]
        out_r = src[unsafe_offset=slot + 1] if ch >= 2 else out_l
        _store_read_release(self.base_addr, r + 1)
        return True
