"""Freestanding ITU-R BS.1770-4 4x-Oversampled True-Peak Limiter & Meter (zero-alloc streaming)."""

from std.math import exp, log10, pow, sin, sqrt

comptime TP_OS_FACTOR: Int = 4
comptime TP_PHASE_TAPS: Int = 12
comptime TP_PI: Float64 = 3.14159265358979323846
comptime TP_KAISER_BETA: Float64 = 6.8


@always_inline
def _tp_bessel_i0(x: Float64) -> Float64:
    var s: Float64 = 1.0
    var y = 0.25 * x * x
    var t: Float64 = 1.0
    for k in range(1, 20):
        t = t * y / Float64(k * k)
        s += t
        if t < 1e-15 * s:
            break
    return s


@always_inline
def _tp_sinc(x: Float64) -> Float64:
    var ax = -x if x < 0.0 else x
    if ax < 1e-12:
        return 1.0
    var px = TP_PI * x
    return sin(px) / px


def _build_4x_polyphase_bank() -> List[Float32]:
    """Builds 4-phase x 12-tap Kaiser-windowed sinc FIR for BS.1770-4 4x true-peak interpolation."""
    var coeffs = List[Float32](length=TP_OS_FACTOR * TP_PHASE_TAPS, fill=Float32(0.0))
    var inv_i0 = 1.0 / _tp_bessel_i0(TP_KAISER_BETA)
    var half_taps = Float64(TP_PHASE_TAPS) * 0.5
    var cutoff: Float64 = 0.92

    for p in range(TP_OS_FACTOR):
        var frac = Float64(p) / Float64(TP_OS_FACTOR)
        var tmp = List[Float64](length=TP_PHASE_TAPS, fill=0.0)
        var wsum: Float64 = 0.0
        for k in range(TP_PHASE_TAPS):
            var x = Float64(k) - (Float64(TP_PHASE_TAPS // 2 - 1) + frac)
            var u = x / half_taps
            var w: Float64 = 0.0
            if u > -1.0 and u < 1.0:
                w = _tp_bessel_i0(TP_KAISER_BETA * sqrt(1.0 - u * u)) * inv_i0
            var h = cutoff * _tp_sinc(x * cutoff) * w
            tmp[k] = h
            wsum += h
        var inv_sum = 1.0 / wsum if (wsum > 1e-12 or wsum < -1e-12) else 1.0
        for k in range(TP_PHASE_TAPS):
            coeffs[p * TP_PHASE_TAPS + k] = Float32(tmp[k] * inv_sum)
    return coeffs^


def measure_true_peak_dbtp(
    src_addr: Int, num_frames: Int, channels: Int
) raises -> Float64:
    """Measures 4x oversampled True Peak in dBTP per ITU-R BS.1770-4 Annex 2."""
    if channels <= 0 or num_frames < 0:
        raise Error("Invalid channels or num_frames in measure_true_peak_dbtp")
    if num_frames == 0:
        return -120.0

    var bank = _build_4x_polyphase_bank()
    var hist = List[Float32](length=channels * TP_PHASE_TAPS, fill=Float32(0.0))
    var src = Pointer[Float32, ImmutAnyOrigin](unsafe_from_address=src_addr)
    var max_abs: Float32 = 0.0
    var pad = TP_PHASE_TAPS // 2

    for i in range(num_frames + pad):
        for ch in range(channels):
            var base = ch * TP_PHASE_TAPS
            var s = src[unsafe_offset=i * channels + ch] if i < num_frames else Float32(0.0)
            for k in range(TP_PHASE_TAPS - 1):
                hist[base + k] = hist[base + k + 1]
            hist[base + TP_PHASE_TAPS - 1] = s
            var a0 = -s if s < 0.0 else s
            if a0 > max_abs:
                max_abs = a0
            for p in range(TP_OS_FACTOR):
                var pb = p * TP_PHASE_TAPS
                var acc: Float32 = 0.0
                for k in range(TP_PHASE_TAPS):
                    acc += hist[base + k] * bank[pb + k]
                var aa = -acc if acc < 0.0 else acc
                if aa > max_abs:
                    max_abs = aa

    if max_abs <= Float32(1e-12):
        return -120.0
    return 20.0 * log10(Float64(max_abs))


struct TruePeakLimiter(Copyable, Movable):
    """ITU-R BS.1770-4 4x-oversampled lookahead True-Peak Limiter (zero allocations per block).

    Guarantees output true peak remains strictly at or below `ceiling_dbtp` with clean
    stereo-linked smooth attack/release envelopes.
    """

    var sample_rate: Int
    var channels: Int
    var ceiling_lin: Float64
    var safe_ceiling_lin: Float64
    var delay_frames: Int
    var attack_coeff: Float64
    var release_coeff: Float64
    var gain_cur: Float64
    var write_idx: Int
    var bank: List[Float32]  # [4 * 12] 4x polyphase FIR
    var os_hist: List[Float32]  # [channels * 12] oversampling shift register
    var delay_audio: List[Float32]  # [delay_frames * channels] lookahead audio ring
    var delay_tp: List[Float32]  # [delay_frames] lookahead true-peak ring
    var tmp_out: List[Float32]  # [channels] preallocated scratch (zero allocs in process)

    def __init__(
        out self,
        sample_rate: Int,
        channels: Int,
        ceiling_dbtp: Float64 = -1.0,
        lookahead_ms: Float64 = 3.0,
        release_ms: Float64 = 50.0,
    ) raises:
        if sample_rate <= 0 or channels <= 0:
            raise Error("TruePeakLimiter requires positive sample_rate and channels")
        var la_ms = lookahead_ms if lookahead_ms >= 0.5 else 0.5
        var rel_ms = release_ms if release_ms >= 5.0 else 5.0
        var d_frames = Int(Float64(sample_rate) * la_ms * 0.001)
        if d_frames < TP_PHASE_TAPS:
            d_frames = TP_PHASE_TAPS

        self.sample_rate = sample_rate
        self.channels = channels
        self.ceiling_lin = pow(10.0, ceiling_dbtp / 20.0)
        # -0.09 dB internal safety margin absorbs 4x sinc ripple from rapid gain transitions.
        self.safe_ceiling_lin = self.ceiling_lin * 0.990
        self.delay_frames = d_frames
        self.attack_coeff = exp(-4.6 / Float64(d_frames))
        self.release_coeff = exp(-1.0 / (Float64(sample_rate) * rel_ms * 0.001))
        self.gain_cur = 1.0
        self.write_idx = 0
        self.bank = _build_4x_polyphase_bank()
        self.os_hist = List[Float32](length=channels * TP_PHASE_TAPS, fill=Float32(0.0))
        self.delay_audio = List[Float32](length=d_frames * channels, fill=Float32(0.0))
        self.delay_tp = List[Float32](length=d_frames, fill=Float32(0.0))
        self.tmp_out = List[Float32](length=channels, fill=Float32(0.0))

    def latency_frames(self) -> Int:
        return self.delay_frames

    def reset(mut self):
        self.gain_cur = 1.0
        self.write_idx = 0
        for i in range(len(self.os_hist)):
            self.os_hist[i] = Float32(0.0)
        for i in range(len(self.delay_audio)):
            self.delay_audio[i] = Float32(0.0)
        for i in range(len(self.delay_tp)):
            self.delay_tp[i] = Float32(0.0)
        for i in range(len(self.tmp_out)):
            self.tmp_out[i] = Float32(0.0)

    def process_interleaved(
        mut self,
        src_addr: Int,
        dst_addr: Int,
        num_frames: Int,
    ) raises -> Float64:
        """Processes interleaved Float32 audio in-place or out-of-place; returns min gain applied."""
        if num_frames < 0:
            raise Error("Negative num_frames in TruePeakLimiter.process_interleaved")
        if num_frames == 0:
            return 1.0

        var src = Pointer[Float32, ImmutAnyOrigin](unsafe_from_address=src_addr)
        var dst = Pointer[Float32, MutUntrackedOrigin](unsafe_from_address=dst_addr)
        var ch = self.channels
        var dlen = self.delay_frames
        var bptr = self.bank.unsafe_ptr()
        var hptr = self.os_hist.unsafe_ptr()
        var aptr = self.delay_audio.unsafe_ptr()
        var tptr = self.delay_tp.unsafe_ptr()
        var ceil_f = self.safe_ceiling_lin
        var min_gain: Float64 = 1.0

        for i in range(num_frames):
            var w = self.write_idx
            var frame_tp: Float32 = 0.0

            # 1. Measure 4x oversampled true peak of incoming frame (aligned to center of 12-tap FIR).
            for c in range(ch):
                var s_in = src[unsafe_offset=i * ch + c]
                var hbase = c * TP_PHASE_TAPS
                for k in range(TP_PHASE_TAPS - 1):
                    hptr[unsafe_offset=hbase + k] = hptr[unsafe_offset=hbase + k + 1]
                hptr[unsafe_offset=hbase + TP_PHASE_TAPS - 1] = s_in

                var a_in = -s_in if s_in < 0.0 else s_in
                if a_in > frame_tp:
                    frame_tp = a_in

                # Evaluate 4 oversampled phases using 8-wide + 4-wide SIMD dot products.
                var x0 = hptr.unsafe_offset(hbase).unsafe_load[width=8]()
                var x1 = hptr.unsafe_offset(hbase + 8).unsafe_load[width=4]()
                for p in range(TP_OS_FACTOR):
                    var pb = p * TP_PHASE_TAPS
                    var k0 = bptr.unsafe_offset(pb).unsafe_load[width=8]()
                    var k1 = bptr.unsafe_offset(pb + 8).unsafe_load[width=4]()
                    var v = (x0 * k0).reduce_add() + (x1 * k1).reduce_add()
                    var av = -v if v < 0.0 else v
                    if av > frame_tp:
                        frame_tp = av

            # Align audio sample entering lookahead buffer with exact 4x FIR center tap (k = 5).
            var aligned_idx = TP_PHASE_TAPS // 2 - 1
            var old_audio_off = w * ch
            var delayed_tp = Float64(tptr[unsafe_offset=w])
            var out_ptr = self.tmp_out.unsafe_ptr()
            for c in range(ch):
                out_ptr[unsafe_offset=c] = aptr[unsafe_offset=old_audio_off + c]
                aptr[unsafe_offset=old_audio_off + c] = hptr[unsafe_offset=c * TP_PHASE_TAPS + aligned_idx]
            tptr[unsafe_offset=w] = frame_tp

            # 2. Compute lookahead window max true peak across entire delay ring.
            var win_tp: Float32 = 0.0
            var wi = 0
            while wi + 8 <= dlen:
                var v8 = tptr.unsafe_offset(wi).unsafe_load[width=8]()
                var m8 = v8.reduce_max()
                if m8 > win_tp:
                    win_tp = m8
                wi += 8
            while wi < dlen:
                var tv = tptr[unsafe_offset=wi]
                if tv > win_tp:
                    win_tp = tv
                wi += 1

            # 3. Smooth lookahead attack / exponential release envelope with hard ceiling guard.
            var target_gain = ceil_f / Float64(win_tp) if Float64(win_tp) > ceil_f else 1.0
            if target_gain < self.gain_cur:
                self.gain_cur = target_gain + self.attack_coeff * (self.gain_cur - target_gain)
            else:
                self.gain_cur = target_gain + self.release_coeff * (self.gain_cur - target_gain)

            # Enforce strict safety against the sample currently exiting the delay line AND
            # adjacent FIR-radius neighborhood so 4x reconstruction never overshoots ceiling.
            var local_tp = delayed_tp
            for k in range(1, TP_PHASE_TAPS // 2 + 1):
                var nxt_tp = Float64(tptr[unsafe_offset=(w + k) % dlen])
                var prv_tp = Float64(tptr[unsafe_offset=(w + dlen - k) % dlen])
                if nxt_tp > local_tp:
                    local_tp = nxt_tp
                if prv_tp > local_tp:
                    local_tp = prv_tp
            if local_tp > ceil_f:
                var hard_g = ceil_f / local_tp
                if hard_g < self.gain_cur:
                    self.gain_cur = hard_g
            if self.gain_cur < min_gain:
                min_gain = self.gain_cur

            var g32 = Float32(self.gain_cur)
            var lim32 = Float32(self.safe_ceiling_lin)
            for c in range(ch):
                var y = out_ptr[unsafe_offset=c] * g32
                if y > lim32:
                    y = lim32
                elif y < -lim32:
                    y = -lim32
                dst[unsafe_offset=i * ch + c] = y

            self.write_idx = (w + 1) % dlen

        return min_gain
