"""Freestanding SIMD Polyphase Audio Resampler (Kaiser-windowed sinc, zero-alloc streaming)."""

from std.math import sin, sqrt

comptime RESAMP_TAPS: Int = 16
comptime RESAMP_HALF: Int = 8
comptime RESAMP_PHASES: Int = 64
comptime RESAMP_PI: Float64 = 3.14159265358979323846
comptime RESAMP_KAISER_BETA: Float64 = 6.5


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


struct PolyphaseResampler(Copyable, Movable):
    """Streaming SIMD polyphase audio resampler supporting 44.1k<->48k and arbitrary ratios.

    Zero heap allocations per `process_interleaved()` call: all filter phases and per-channel
    sliding history buffers are preallocated during initialization.
    """

    var src_rate: Int
    var dst_rate: Int
    var channels: Int
    var step: Float64  # input frames consumed per output frame (= src_rate / dst_rate)
    var frac_pos: Float64  # fractional position inside current input frame [0.0, 1.0)
    var ring_len: Int  # >= 2 * RESAMP_TAPS for contiguous 16-tap SIMD window
    var ring_pos: Int  # write cursor inside planar per-channel double-ring
    var history: List[Float32]  # [channels][2 * RESAMP_TAPS] mirrored ring buffer
    var table: List[Float32]  # [(RESAMP_PHASES + 1) * RESAMP_TAPS] normalized phase coeffs
    var coeffs_diff: List[Float32]  # [RESAMP_PHASES * RESAMP_TAPS] delta to next phase

    def __init__(out self, src_rate: Int, dst_rate: Int, channels: Int) raises:
        if src_rate <= 0 or dst_rate <= 0 or channels <= 0:
            raise Error("PolyphaseResampler requires positive src_rate, dst_rate, and channels")
        self.src_rate = src_rate
        self.dst_rate = dst_rate
        self.channels = channels
        self.step = Float64(src_rate) / Float64(dst_rate)
        self.frac_pos = 0.0
        self.ring_len = RESAMP_TAPS
        self.ring_pos = 0
        self.history = List[Float32](length=channels * 2 * RESAMP_TAPS, fill=Float32(0.0))
        self.table = List[Float32](length=(RESAMP_PHASES + 1) * RESAMP_TAPS, fill=Float32(0.0))
        self.coeffs_diff = List[Float32](length=RESAMP_PHASES * RESAMP_TAPS, fill=Float32(0.0))
        self._build_filter_bank(self.step)

    def _build_filter_bank(mut self, ratio_src_over_dst: Float64):
        # Anti-aliasing cutoff: slightly below Nyquist of the lower rate.
        var cutoff = 0.94 / ratio_src_over_dst if ratio_src_over_dst > 1.0 else 0.96
        if cutoff < 0.05:
            cutoff = 0.05
        var inv_i0 = 1.0 / _bessel_i0(RESAMP_KAISER_BETA)
        var half_f = Float64(RESAMP_HALF)

        for p in range(RESAMP_PHASES + 1):
            var frac = Float64(p) / Float64(RESAMP_PHASES)
            var wsum: Float64 = 0.0
            var tmp = List[Float64](length=RESAMP_TAPS, fill=0.0)
            for k in range(RESAMP_TAPS):
                # History window order: oldest sample at k=0 .. newest at k=15.
                # Center sits at k = RESAMP_HALF - 1 + frac (between tap 7 and tap 8).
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
                self.table[base + k] = Float32(tmp[k] * inv_sum)

        for p in range(RESAMP_PHASES):
            var b0 = p * RESAMP_TAPS
            var b1 = (p + 1) * RESAMP_TAPS
            for k in range(RESAMP_TAPS):
                self.coeffs_diff[b0 + k] = self.table[b1 + k] - self.table[b0 + k]

    def set_ratio(mut self, src_over_dst: Float64) raises:
        """Dynamically updates the resampling ratio without reallocating internal buffers."""
        if src_over_dst <= 0.01 or src_over_dst > 16.0:
            raise Error("PolyphaseResampler ratio out of supported range (0.01..16.0)")
        self.step = src_over_dst
        self._build_filter_bank(src_over_dst)

    def reset(mut self):
        self.frac_pos = 0.0
        self.ring_pos = 0
        for i in range(len(self.history)):
            self.history[i] = Float32(0.0)

    def latency_frames(self) -> Int:
        return RESAMP_HALF

    def max_output_frames(self, in_frames: Int) -> Int:
        return Int(Float64(in_frames) / self.step) + 4

    @always_inline
    def _push_frame(mut self, src: Pointer[Float32, ImmutAnyOrigin], frame_off: Int):
        var wp = self.ring_pos
        var hptr = self.history.unsafe_ptr()
        for ch in range(self.channels):
            var ch_base = ch * (2 * RESAMP_TAPS)
            var s = src[unsafe_offset=frame_off + ch]
            hptr[unsafe_offset=ch_base + wp] = s
            hptr[unsafe_offset=ch_base + wp + RESAMP_TAPS] = s
        self.ring_pos = (wp + 1) & (RESAMP_TAPS - 1)

    @always_inline
    def _push_zero_frame(mut self):
        var wp = self.ring_pos
        var hptr = self.history.unsafe_ptr()
        for ch in range(self.channels):
            var ch_base = ch * (2 * RESAMP_TAPS)
            hptr[unsafe_offset=ch_base + wp] = Float32(0.0)
            hptr[unsafe_offset=ch_base + wp + RESAMP_TAPS] = Float32(0.0)
        self.ring_pos = (wp + 1) & (RESAMP_TAPS - 1)

    @always_inline
    def _emit_output_frame(
        self, dst: Pointer[Float32, MutUntrackedOrigin], out_off: Int, frac: Float64
    ):
        var scaled = frac * Float64(RESAMP_PHASES)
        var pi = Int(scaled)
        if pi >= RESAMP_PHASES:
            pi = RESAMP_PHASES - 1
        elif pi < 0:
            pi = 0
        var alpha = Float32(scaled - Float64(pi))
        var a_vec = SIMD[DType.float32, 8](alpha)

        var tptr = self.table.unsafe_ptr()
        var dptr = self.coeffs_diff.unsafe_ptr()
        var t_off = pi * RESAMP_TAPS
        var c0 = tptr.unsafe_offset(t_off).unsafe_load[width=8]() + a_vec * dptr.unsafe_offset(t_off).unsafe_load[width=8]()
        var c1 = tptr.unsafe_offset(t_off + 8).unsafe_load[width=8]() + a_vec * dptr.unsafe_offset(t_off + 8).unsafe_load[width=8]()

        var hptr = self.history.unsafe_ptr()
        var rp = self.ring_pos  # oldest sample sits at rp; 16 contiguous samples at [rp .. rp+15]!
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
    ) raises -> Int:
        """Resamples interleaved Float32 frames with zero allocations per call."""
        if in_frames < 0 or dst_cap_frames < 0:
            raise Error("Negative frame count in PolyphaseResampler.process_interleaved")
        if in_frames == 0:
            return 0
        var src = Pointer[Float32, ImmutAnyOrigin](unsafe_from_address=src_addr)
        var dst = Pointer[Float32, MutUntrackedOrigin](unsafe_from_address=dst_addr)
        var ch = self.channels
        var out_n = 0

        for i in range(in_frames):
            self._push_frame(src, i * ch)
            while self.frac_pos < 1.0:
                if out_n >= dst_cap_frames:
                    raise Error("PolyphaseResampler output buffer capacity exceeded")
                self._emit_output_frame(dst, out_n * ch, self.frac_pos)
                out_n += 1
                self.frac_pos += self.step
            self.frac_pos -= 1.0

        return out_n

    def flush_interleaved(
        mut self, dst_addr: Int, dst_cap_frames: Int
    ) raises -> Int:
        """Flushes trailing filter latency (`RESAMP_HALF` input frames of zero padding)."""
        var dst = Pointer[Float32, MutUntrackedOrigin](unsafe_from_address=dst_addr)
        var ch = self.channels
        var out_n = 0
        for _ in range(RESAMP_HALF):
            self._push_zero_frame()
            while self.frac_pos < 1.0:
                if out_n >= dst_cap_frames:
                    raise Error("PolyphaseResampler output buffer capacity exceeded during flush")
                self._emit_output_frame(dst, out_n * ch, self.frac_pos)
                out_n += 1
                self.frac_pos += self.step
            self.frac_pos -= 1.0
        return out_n
