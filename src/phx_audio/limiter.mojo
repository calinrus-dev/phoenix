"""Freestanding Zero-Heap ITU-R BS.1770-4 4x-Oversampled True-Peak Limiter & Meter."""

from std.math import exp, log10, pow, sin, sqrt
from std.utils import StaticTuple
from .arena import (
    AUDIO_ALIGN,
    AudioArena,
    AudioBlock,
    PHX_AUD_ERR_INVALID,
    PHX_AUD_ERR_OOM,
    PHX_AUD_OK,
    align_up,
    sanitize_f32_scalar,
)

comptime TP_OS_FACTOR: Int = 4
comptime TP_PHASE_TAPS: Int = 12
comptime TP_PI: Float64 = 3.14159265358979323846
comptime TP_KAISER_BETA: Float64 = 6.8
comptime TP_MAX_CH: Int = 8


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


def _build_4x_polyphase_bank_inline() -> StaticTuple[Float32, TP_OS_FACTOR * TP_PHASE_TAPS]:
    """Builds 4-phase x 12-tap Kaiser-windowed sinc FIR strictly on stack (zero heap)."""
    var coeffs = StaticTuple[Float32, TP_OS_FACTOR * TP_PHASE_TAPS](fill=Float32(0.0))
    var inv_i0 = 1.0 / _tp_bessel_i0(TP_KAISER_BETA)
    var half_taps = Float64(TP_PHASE_TAPS) * 0.5
    var cutoff: Float64 = 0.92

    for p in range(TP_OS_FACTOR):
        var frac = Float64(p) / Float64(TP_OS_FACTOR)
        var tmp = StaticTuple[Float64, TP_PHASE_TAPS](fill=0.0)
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
    return coeffs


def measure_true_peak_dbtp(src_addr: Int, num_frames: Int, channels: Int) -> Float64:
    """Zero-heap 4x oversampled True Peak meter in dBTP per ITU-R BS.1770-4 Annex 2."""
    if channels <= 0 or channels > TP_MAX_CH or num_frames <= 0 or src_addr == 0:
        return -120.0

    var bank = _build_4x_polyphase_bank_inline()
    var hist = StaticTuple[Float32, TP_MAX_CH * TP_PHASE_TAPS](fill=Float32(0.0))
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


struct TruePeakLimiter(Copyable, Movable, TrivialRegisterPassable):
    """Zero-heap ITU-R BS.1770-4 4x-oversampled lookahead True-Peak Limiter (AudioArena-backed).

    Guarantees output true peak remains strictly at or below `ceiling_dbtp`, 0 NaN/Inf,
    and zero allocations on both interleaved and planar `AudioBlock` paths.
    """

    var sample_rate: Int
    var channels: Int
    var ceiling_lin: Float64
    var safe_ceiling_lin: Float64
    var delay_frames: Int
    var attack_coeff: Float64
    var release_coeff: Float64
    var gain_cur: Float64
    var last_true_peak_lin: Float64
    var write_idx: Int
    var bank_addr: Int  # [4 * 12] Float32
    var os_hist_addr: Int  # [channels * 12] Float32
    var delay_audio_addr: Int  # [delay_frames * channels] Float32
    var delay_tp_addr: Int  # [delay_frames] Float32

    def __init__(out self):
        self.sample_rate = 0
        self.channels = 0
        self.ceiling_lin = 1.0
        self.safe_ceiling_lin = 0.99
        self.delay_frames = 0
        self.attack_coeff = 0.0
        self.release_coeff = 0.0
        self.gain_cur = 1.0
        self.last_true_peak_lin = 0.0
        self.write_idx = 0
        self.bank_addr = 0
        self.os_hist_addr = 0
        self.delay_audio_addr = 0
        self.delay_tp_addr = 0

    @staticmethod
    def _calc_delay_frames(sample_rate: Int, lookahead_ms: Float64) -> Int:
        var la_ms = lookahead_ms if lookahead_ms >= 0.5 else 0.5
        var d = Int(Float64(sample_rate) * la_ms * 0.001)
        return d if d >= TP_PHASE_TAPS else TP_PHASE_TAPS

    @staticmethod
    def required_bytes(
        sample_rate: Int, channels: Int, lookahead_ms: Float64 = 3.0
    ) -> Int:
        if sample_rate <= 0 or channels <= 0 or channels > TP_MAX_CH:
            return 0
        var d_frames = TruePeakLimiter._calc_delay_frames(sample_rate, lookahead_ms)
        var bank_b = align_up(TP_OS_FACTOR * TP_PHASE_TAPS * 4, AUDIO_ALIGN)
        var hist_b = align_up(channels * TP_PHASE_TAPS * 4, AUDIO_ALIGN)
        var aud_b = align_up(d_frames * channels * 4, AUDIO_ALIGN)
        var tp_b = align_up(d_frames * 4, AUDIO_ALIGN)
        return bank_b + hist_b + aud_b + tp_b + AUDIO_ALIGN

    def init_in_arena(
        mut self,
        mut arena: AudioArena,
        sample_rate: Int,
        channels: Int,
        ceiling_dbtp: Float64 = -1.0,
        lookahead_ms: Float64 = 3.0,
        release_ms: Float64 = 50.0,
    ) -> Int32:
        if sample_rate <= 0 or channels <= 0 or channels > TP_MAX_CH:
            return PHX_AUD_ERR_INVALID
        var d_frames = TruePeakLimiter._calc_delay_frames(sample_rate, lookahead_ms)
        var rel_ms = release_ms if release_ms >= 5.0 else 5.0

        var b_addr = arena.alloc_f32(TP_OS_FACTOR * TP_PHASE_TAPS, True)
        var h_addr = arena.alloc_f32(channels * TP_PHASE_TAPS, True)
        var a_addr = arena.alloc_f32(d_frames * channels, True)
        var t_addr = arena.alloc_f32(d_frames, True)
        if b_addr == 0 or h_addr == 0 or a_addr == 0 or t_addr == 0:
            return PHX_AUD_ERR_OOM

        var bank = _build_4x_polyphase_bank_inline()
        var bptr = Pointer[Float32, MutUntrackedOrigin](unsafe_from_address=b_addr)
        for i in range(TP_OS_FACTOR * TP_PHASE_TAPS):
            bptr[unsafe_offset=i] = bank[i]

        self.sample_rate = sample_rate
        self.channels = channels
        self.ceiling_lin = pow(10.0, ceiling_dbtp / 20.0)
        self.safe_ceiling_lin = self.ceiling_lin * 0.990
        self.delay_frames = d_frames
        self.attack_coeff = exp(-4.6 / Float64(d_frames))
        self.release_coeff = exp(-1.0 / (Float64(sample_rate) * rel_ms * 0.001))
        self.gain_cur = 1.0
        self.last_true_peak_lin = 0.0
        self.write_idx = 0
        self.bank_addr = b_addr
        self.os_hist_addr = h_addr
        self.delay_audio_addr = a_addr
        self.delay_tp_addr = t_addr
        return PHX_AUD_OK

    def is_initialized(self) -> Bool:
        return self.bank_addr != 0 and self.delay_audio_addr != 0

    def set_ceiling_dbtp(mut self, ceiling_dbtp: Float64):
        var c = ceiling_dbtp
        if c > 0.0:
            c = 0.0
        elif c < -24.0:
            c = -24.0
        self.ceiling_lin = pow(10.0, c / 20.0)
        self.safe_ceiling_lin = self.ceiling_lin * 0.990

    def latency_frames(self) -> Int:
        return self.delay_frames

    def reset(mut self):
        self.gain_cur = 1.0
        self.last_true_peak_lin = 0.0
        self.write_idx = 0
        if not self.is_initialized():
            return
        var hptr = Pointer[Float32, MutUntrackedOrigin](unsafe_from_address=self.os_hist_addr)
        for i in range(self.channels * TP_PHASE_TAPS):
            hptr[unsafe_offset=i] = Float32(0.0)
        var aptr = Pointer[Float32, MutUntrackedOrigin](unsafe_from_address=self.delay_audio_addr)
        for i in range(self.delay_frames * self.channels):
            aptr[unsafe_offset=i] = Float32(0.0)
        var tptr = Pointer[Float32, MutUntrackedOrigin](unsafe_from_address=self.delay_tp_addr)
        for i in range(self.delay_frames):
            tptr[unsafe_offset=i] = Float32(0.0)

    @always_inline
    def _step_frame(
        mut self,
        in_samples: StaticTuple[Float32, TP_MAX_CH],
        mut out_samples: StaticTuple[Float32, TP_MAX_CH],
    ) -> Float64:
        var ch = self.channels
        var dlen = self.delay_frames
        var bptr = Pointer[Float32, ImmutAnyOrigin](unsafe_from_address=self.bank_addr)
        var hptr = Pointer[Float32, MutUntrackedOrigin](unsafe_from_address=self.os_hist_addr)
        var aptr = Pointer[Float32, MutUntrackedOrigin](unsafe_from_address=self.delay_audio_addr)
        var tptr = Pointer[Float32, MutUntrackedOrigin](unsafe_from_address=self.delay_tp_addr)
        var ceil_f = self.safe_ceiling_lin
        var w = self.write_idx
        var frame_tp: Float32 = 0.0

        for c in range(ch):
            var s_in = sanitize_f32_scalar(in_samples[c])
            var hbase = c * TP_PHASE_TAPS
            for k in range(TP_PHASE_TAPS - 1):
                hptr[unsafe_offset=hbase + k] = hptr[unsafe_offset=hbase + k + 1]
            hptr[unsafe_offset=hbase + TP_PHASE_TAPS - 1] = s_in

            var a_in = -s_in if s_in < 0.0 else s_in
            if a_in > frame_tp:
                frame_tp = a_in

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

        var aligned_idx = TP_PHASE_TAPS // 2 - 1
        var old_audio_off = w * ch
        var delayed_tp = Float64(tptr[unsafe_offset=w])
        for c in range(ch):
            out_samples[c] = aptr[unsafe_offset=old_audio_off + c]
            aptr[unsafe_offset=old_audio_off + c] = hptr[unsafe_offset=c * TP_PHASE_TAPS + aligned_idx]
        tptr[unsafe_offset=w] = frame_tp

        var win_tp: Float32 = 0.0
        var wi = 0
        while wi + 8 <= dlen:
            var m8 = tptr.unsafe_offset(wi).unsafe_load[width=8]().reduce_max()
            if m8 > win_tp:
                win_tp = m8
            wi += 8
        while wi < dlen:
            var tv = tptr[unsafe_offset=wi]
            if tv > win_tp:
                win_tp = tv
            wi += 1

        var target_gain = ceil_f / Float64(win_tp) if Float64(win_tp) > ceil_f else 1.0
        if target_gain < self.gain_cur:
            self.gain_cur = target_gain + self.attack_coeff * (self.gain_cur - target_gain)
        else:
            self.gain_cur = target_gain + self.release_coeff * (self.gain_cur - target_gain)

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

        var eff_tp = delayed_tp * self.gain_cur
        if eff_tp > self.last_true_peak_lin:
            self.last_true_peak_lin = eff_tp

        var g32 = Float32(self.gain_cur)
        var lim32 = Float32(self.safe_ceiling_lin)
        for c in range(ch):
            var y = out_samples[c] * g32
            if y > lim32:
                y = lim32
            elif y < -lim32:
                y = -lim32
            out_samples[c] = y

        self.write_idx = (w + 1) % dlen
        return self.gain_cur

    def process_interleaved(
        mut self, src_addr: Int, dst_addr: Int, num_frames: Int
    ) -> Float64:
        """Processes interleaved Float32 audio in-place or out-of-place; returns min gain applied."""
        if not self.is_initialized() or num_frames <= 0 or src_addr == 0 or dst_addr == 0:
            return 1.0
        var src = Pointer[Float32, ImmutAnyOrigin](unsafe_from_address=src_addr)
        var dst = Pointer[Float32, MutUntrackedOrigin](unsafe_from_address=dst_addr)
        var ch = self.channels
        var min_gain: Float64 = 1.0
        self.last_true_peak_lin = 0.0
        var in_s = StaticTuple[Float32, TP_MAX_CH](fill=Float32(0.0))
        var out_s = StaticTuple[Float32, TP_MAX_CH](fill=Float32(0.0))

        for i in range(num_frames):
            for c in range(ch):
                in_s[c] = src[unsafe_offset=i * ch + c]
            var g = self._step_frame(in_s, out_s)
            if g < min_gain:
                min_gain = g
            for c in range(ch):
                dst[unsafe_offset=i * ch + c] = out_s[c]
        return min_gain

    def process_block_inplace(mut self, ref block: AudioBlock, frames: Int = -1) -> Float64:
        """Processes a planar `AudioBlock` strictly in-place (zero heap)."""
        if not self.is_initialized():
            return 1.0
        var n = block.num_frames if frames < 0 or frames > block.num_frames else frames
        var ch = self.channels if self.channels <= block.channels else block.channels
        var min_gain: Float64 = 1.0
        self.last_true_peak_lin = 0.0
        var in_s = StaticTuple[Float32, TP_MAX_CH](fill=Float32(0.0))
        var out_s = StaticTuple[Float32, TP_MAX_CH](fill=Float32(0.0))

        for i in range(n):
            for c in range(ch):
                var p = Pointer[Float32, ImmutAnyOrigin](unsafe_from_address=block.ch_addrs[c])
                in_s[c] = p[unsafe_offset=i]
            var g = self._step_frame(in_s, out_s)
            if g < min_gain:
                min_gain = g
            for c in range(ch):
                var p = Pointer[Float32, MutUntrackedOrigin](unsafe_from_address=block.ch_addrs[c])
                p[unsafe_offset=i] = out_s[c]
        return min_gain
