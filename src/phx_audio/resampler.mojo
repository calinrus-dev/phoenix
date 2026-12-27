"""Freestanding Zero-Heap SIMD Polyphase Audio Resampler (Kaiser-windowed sinc, AudioArena-backed)."""

from std.math import sin, sqrt
from std.utils import StaticTuple
from .arena import (
    ptr_imm,
    AUDIO_ALIGN,
    AudioArena,
    PHX_AUD_ERR_CAPACITY,
    PHX_AUD_ERR_INVALID,
    PHX_AUD_ERR_NOT_READY,
    PHX_AUD_ERR_OOM,
    PHX_AUD_OK,
    align_up,
)

comptime RESAMP_TAPS: Int = 16
comptime RESAMP_HALF: Int = 8
comptime RESAMP_PHASES: Int = 64
comptime RESAMP_PI: Float64 = 3.14159265358979323846
comptime RESAMP_KAISER_BETA: Float64 = 6.5
comptime RESAMP_MAX_CH: Int = 8


@always_inline
def _bessel_i0(x: Float64) -> Float64:
    """Modified Bessel function of the first kind I0(x) via power series (< 1e-12 rel error)."""
    var sum: Float64 = 1.0
    var y = 0.25 * x * x
    var t: Float64 = 1.0
    for k in range(1, 22):
        t = t * y / Float64(k * k)
        sum += t
        if t < 1e-15 * sum:
            break
    return sum


@always_inline
def _sinc_f64(x: Float64) -> Float64:
    var ax = -x if x < 0.0 else x
    if ax < 1e-12:
        return 1.0
    var px = RESAMP_PI * x
    return sin(px) / px


struct PolyphaseResampler(Copyable, Movable, TrivialRegisterPassable):
    """Zero-heap streaming SIMD polyphase audio resampler supporting 44.1k<->48k & arbitrary ratios.

    All filter phases and per-channel sliding history rings live inside a caller-supplied
    64B-aligned `AudioArena` (`required_bytes()` + `init_in_arena()`). Zero heap, zero `raises`.
    """

    var src_rate: Int
    var dst_rate: Int
    var channels: Int
    var step: Float64
    var frac_pos: Float64
    var ring_len: Int
    var ring_pos: Int
    var history_addr: Int  # [channels * 2 * RESAMP_TAPS] Float32
    var table_addr: Int  # [(RESAMP_PHASES + 1) * RESAMP_TAPS] Float32
    var diff_addr: Int  # [RESAMP_PHASES * RESAMP_TAPS] Float32

    def __init__(out self):
        self.src_rate = 0
        self.dst_rate = 0
        self.channels = 0
        self.step = 1.0
        self.frac_pos = 0.0
        self.ring_len = RESAMP_TAPS
        self.ring_pos = 0
        self.history_addr = 0
        self.table_addr = 0
        self.diff_addr = 0

    @staticmethod
    def required_bytes(channels: Int) -> Int:
        if channels <= 0 or channels > RESAMP_MAX_CH:
            return 0
        var hist_b = align_up(channels * 2 * RESAMP_TAPS * 4, AUDIO_ALIGN)
        var tab_b = align_up((RESAMP_PHASES + 1) * RESAMP_TAPS * 4, AUDIO_ALIGN)
        var diff_b = align_up(RESAMP_PHASES * RESAMP_TAPS * 4, AUDIO_ALIGN)
        return hist_b + tab_b + diff_b + AUDIO_ALIGN

    def init_in_arena(
        mut self,
        mut arena: AudioArena,
        src_rate: Int,
        dst_rate: Int,
        channels: Int,
    ) -> Int32:
        if src_rate <= 0 or dst_rate <= 0 or channels <= 0 or channels > RESAMP_MAX_CH:
            return PHX_AUD_ERR_INVALID
        var h_addr = arena.alloc_f32(channels * 2 * RESAMP_TAPS, True)
        var t_addr = arena.alloc_f32((RESAMP_PHASES + 1) * RESAMP_TAPS, True)
        var d_addr = arena.alloc_f32(RESAMP_PHASES * RESAMP_TAPS, True)
        if h_addr == 0 or t_addr == 0 or d_addr == 0:
            return PHX_AUD_ERR_OOM

        self.src_rate = src_rate
        self.dst_rate = dst_rate
        self.channels = channels
        self.step = Float64(src_rate) / Float64(dst_rate)
        self.frac_pos = 0.0
        self.ring_len = RESAMP_TAPS
        self.ring_pos = 0
        self.history_addr = h_addr
        self.table_addr = t_addr
        self.diff_addr = d_addr
        self._build_filter_bank(self.step)
        return PHX_AUD_OK

    def is_initialized(self) -> Bool:
        return self.history_addr != 0 and self.table_addr != 0 and self.diff_addr != 0

    def _build_filter_bank(mut self, ratio_src_over_dst: Float64):
        var cutoff = 0.94 / ratio_src_over_dst if ratio_src_over_dst > 1.0 else 0.96
        if cutoff < 0.05:
            cutoff = 0.05
        var inv_i0 = 1.0 / _bessel_i0(RESAMP_KAISER_BETA)
        var half_f = Float64(RESAMP_HALF)
        var tptr = Pointer[Float32, MutUntrackedOrigin](unsafe_from_address=self.table_addr)
        var dptr = Pointer[Float32, MutUntrackedOrigin](unsafe_from_address=self.diff_addr)

        for p in range(RESAMP_PHASES + 1):
            var frac = Float64(p) / Float64(RESAMP_PHASES)
            var wsum: Float64 = 0.0
            var tmp = StaticTuple[Float64, RESAMP_TAPS](fill=0.0)
            for k in range(RESAMP_TAPS):
                var x = Float64(k) - (Float64(RESAMP_HALF - 1) + frac)
                var u = x / half_f
                var w: Float64 = 0.0
                if u > -1.0 and u < 1.0:
                    w = _bessel_i0(RESAMP_KAISER_BETA * sqrt(1.0 - u * u)) * inv_i0
                var h = cutoff * _sinc_f64(x * cutoff) * w
                tmp[k] = h
                wsum += h
            var inv_sum = 1.0 / wsum if (wsum > 1e-12 or wsum < -1e-12) else 1.0
            var base = p * RESAMP_TAPS
            for k in range(RESAMP_TAPS):
                tptr[unsafe_offset=base + k] = Float32(tmp[k] * inv_sum)

        for p in range(RESAMP_PHASES):
            var b0 = p * RESAMP_TAPS
            var b1 = (p + 1) * RESAMP_TAPS
            for k in range(RESAMP_TAPS):
                dptr[unsafe_offset=b0 + k] = tptr[unsafe_offset=b1 + k] - tptr[unsafe_offset=b0 + k]

    def set_ratio(mut self, src_over_dst: Float64) -> Int32:
        if not self.is_initialized():
            return PHX_AUD_ERR_NOT_READY
        if src_over_dst <= 0.01 or src_over_dst > 16.0:
            return PHX_AUD_ERR_INVALID
        self.step = src_over_dst
        self._build_filter_bank(src_over_dst)
        return PHX_AUD_OK

    def reset(mut self):
        self.frac_pos = 0.0
        self.ring_pos = 0
        if self.history_addr == 0:
            return
        var hptr = Pointer[Float32, MutUntrackedOrigin](unsafe_from_address=self.history_addr)
        var total = self.channels * 2 * RESAMP_TAPS
        for i in range(total):
            hptr[unsafe_offset=i] = Float32(0.0)

    def latency_frames(self) -> Int:
        return RESAMP_HALF

    def max_output_frames(self, in_frames: Int) -> Int:
        return Int(Float64(in_frames) / self.step) + 4

    @always_inline
    def _push_frame(mut self, src: Pointer[Float32, ImmAnyOrigin], frame_off: Int):
        var wp = self.ring_pos
        var hptr = Pointer[Float32, MutUntrackedOrigin](unsafe_from_address=self.history_addr)
        for ch in range(self.channels):
            var ch_base = ch * (2 * RESAMP_TAPS)
            var s = src[unsafe_offset=frame_off + ch]
            hptr[unsafe_offset=ch_base + wp] = s
            hptr[unsafe_offset=ch_base + wp + RESAMP_TAPS] = s
        self.ring_pos = (wp + 1) & (RESAMP_TAPS - 1)

    @always_inline
    def _push_zero_frame(mut self):
        var wp = self.ring_pos
        var hptr = Pointer[Float32, MutUntrackedOrigin](unsafe_from_address=self.history_addr)
        for ch in range(self.channels):
            var ch_base = ch * (2 * RESAMP_TAPS)
            hptr[unsafe_offset=ch_base + wp] = Float32(0.0)
            hptr[unsafe_offset=ch_base + wp + RESAMP_TAPS] = Float32(0.0)
        self.ring_pos = (wp + 1) & (RESAMP_TAPS - 1)

    @always_inline
    def _phase_taps(
        self, frac: Float64, mut c0: SIMD[DType.float32, 8], mut c1: SIMD[DType.float32, 8]
    ):
        """Blends the two filter phases around `frac` into the first and last 8 taps."""
        var scaled = frac * Float64(RESAMP_PHASES)
        var pi = Int(scaled)
        if pi >= RESAMP_PHASES:
            pi = RESAMP_PHASES - 1
        elif pi < 0:
            pi = 0
        var alpha = Float32(scaled - Float64(pi))
        var a_vec = SIMD[DType.float32, 8](alpha)

        var tptr = ptr_imm[Float32](self.table_addr)
        var dptr = ptr_imm[Float32](self.diff_addr)
        var t_off = pi * RESAMP_TAPS
        c0 = tptr.unsafe_offset(t_off).unsafe_load[width=8]() + a_vec * dptr.unsafe_offset(t_off).unsafe_load[width=8]()
        c1 = tptr.unsafe_offset(t_off + 8).unsafe_load[width=8]() + a_vec * dptr.unsafe_offset(t_off + 8).unsafe_load[width=8]()

    @always_inline
    def filter_window(
        self, window_addr: Int, channels: Int, frac: Float64
    ) -> SIMD[DType.float32, 2]:
        """Interpolates `RESAMP_TAPS` consecutive mono or stereo frames that are already in memory.

        The result lies `frac` of a frame after frame `RESAMP_HALF - 1` of the window. It keeps no
        history and adds no latency, so any number of readers can share one filter bank.
        """
        var c0 = SIMD[DType.float32, 8](0.0)
        var c1 = SIMD[DType.float32, 8](0.0)
        self._phase_taps(frac, c0, c1)

        var x = ptr_imm[Float32](window_addr)
        if channels == 1:
            var x0 = x.unsafe_offset(0).unsafe_load[width=8]()
            var x1 = x.unsafe_offset(8).unsafe_load[width=8]()
            var mono = (x0 * c0 + x1 * c1).reduce_add()
            return SIMD[DType.float32, 2](mono, mono)

        var acc = SIMD[DType.float32, 2](0.0)
        for k in range(8):
            acc += x.unsafe_offset(2 * k).unsafe_load[width=2]() * c0[k]
            acc += x.unsafe_offset(2 * k + 16).unsafe_load[width=2]() * c1[k]
        return acc

    @always_inline
    def _emit_output_frame(
        self, dst: Pointer[Float32, MutUntrackedOrigin], out_off: Int, frac: Float64
    ):
        var c0 = SIMD[DType.float32, 8](0.0)
        var c1 = SIMD[DType.float32, 8](0.0)
        self._phase_taps(frac, c0, c1)

        var hptr = Pointer[Float32, ImmAnyOrigin](unsafe_from_address=self.history_addr)
        var rp = self.ring_pos
        for ch in range(self.channels):
            var base = ch * (2 * RESAMP_TAPS) + rp
            var x0 = hptr.unsafe_offset(base).unsafe_load[width=8]()
            var x1 = hptr.unsafe_offset(base + 8).unsafe_load[width=8]()
            var acc = (x0 * c0 + x1 * c1).reduce_add()
            dst[unsafe_offset=out_off + ch] = acc

    def process_interleaved(
        mut self,
        src_addr: Int,
        in_frames: Int,
        dst_addr: Int,
        dst_cap_frames: Int,
    ) -> Int:
        """Resamples interleaved Float32 frames. Returns output frame count (>= 0) or negative PHX_AUD_ERR_*."""
        if not self.is_initialized():
            return Int(PHX_AUD_ERR_NOT_READY)
        if in_frames < 0 or dst_cap_frames < 0:
            return Int(PHX_AUD_ERR_INVALID)
        if in_frames == 0:
            return 0
        var src = Pointer[Float32, ImmAnyOrigin](unsafe_from_address=src_addr)
        var dst = Pointer[Float32, MutUntrackedOrigin](unsafe_from_address=dst_addr)
        var ch = self.channels
        var out_n = 0

        for i in range(in_frames):
            self._push_frame(src, i * ch)
            while self.frac_pos < 1.0:
                if out_n >= dst_cap_frames:
                    return Int(PHX_AUD_ERR_CAPACITY)
                self._emit_output_frame(dst, out_n * ch, self.frac_pos)
                out_n += 1
                self.frac_pos += self.step
            self.frac_pos -= 1.0

        return out_n

    def flush_interleaved(mut self, dst_addr: Int, dst_cap_frames: Int) -> Int:
        """Flushes trailing filter latency (`RESAMP_HALF` frames). Returns frames emitted or negative error."""
        if not self.is_initialized():
            return Int(PHX_AUD_ERR_NOT_READY)
        if dst_cap_frames < 0:
            return Int(PHX_AUD_ERR_INVALID)
        var dst = Pointer[Float32, MutUntrackedOrigin](unsafe_from_address=dst_addr)
        var ch = self.channels
        var out_n = 0
        for _ in range(RESAMP_HALF):
            self._push_zero_frame()
            while self.frac_pos < 1.0:
                if out_n >= dst_cap_frames:
                    return Int(PHX_AUD_ERR_CAPACITY)
                self._emit_output_frame(dst, out_n * ch, self.frac_pos)
                out_n += 1
                self.frac_pos += self.step
            self.frac_pos -= 1.0
        return out_n
