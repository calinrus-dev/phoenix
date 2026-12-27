"""Freestanding 64B-aligned AudioArena, planar SIMD AudioBlock, and RT NaN/Inf/denormal guards.

Strictly zero-heap, zero-CRT, zero-raises, zero-PAL. All memory is supplied by the caller.
"""

from std.memory import bitcast
from std.utils import StaticTuple

# Standard freestanding error/status codes (shared across all phx_audio modules)
comptime PHX_AUD_OK: Int32 = 0
comptime PHX_AUD_ERR_INVALID: Int32 = -1
comptime PHX_AUD_ERR_OOM: Int32 = -2
comptime PHX_AUD_ERR_CAPACITY: Int32 = -3
comptime PHX_AUD_ERR_FORMAT: Int32 = -4
comptime PHX_AUD_ERR_EMPTY: Int32 = -5
comptime PHX_AUD_ERR_FULL: Int32 = -6
comptime PHX_AUD_ERR_NOT_READY: Int32 = -7

comptime AUDIO_ALIGN: Int = 64
comptime AUDIO_SIMD_W: Int = 8
comptime MAX_BLOCK_CH: Int = 8
comptime MIN_BLOCK_FRAMES: Int = 1
comptime MAX_BLOCK_FRAMES: Int = 4096


@always_inline
def align_up(value: Int, alignment: Int = AUDIO_ALIGN) -> Int:
    """Rounds `value` up to the next multiple of `alignment` (power of two)."""
    var mask = alignment - 1
    return (value + mask) & ~mask


@always_inline
def sanitize_f32_scalar(x: Float32) -> Float32:
    """Flushes NaN, +/-Inf, and subnormals (< 1e-25) to +0.0 without branches on normal values."""
    var bits = bitcast[DType.uint32, 1](x)
    var exp = bits & 0x7F800000
    # NaN/Inf has exponent 0x7F800000; subnormal/zero has exponent 0x00000000.
    if exp == 0x7F800000 or exp == 0:
        return Float32(0.0)
    var ax = -x if x < Float32(0.0) else x
    if ax < Float32(1e-25):
        return Float32(0.0)
    return x


@always_inline
def sanitize_f32_simd[W: Int](v: SIMD[DType.float32, W]) -> SIMD[DType.float32, W]:
    """Branchless SIMD NaN / Inf / subnormal guard (W lanes in parallel)."""
    var bits = bitcast[DType.uint32, W](v)
    var exp = bits & SIMD[DType.uint32, W](0x7F800000)
    var is_bad = exp.eq(SIMD[DType.uint32, W](0x7F800000)) | exp.eq(SIMD[DType.uint32, W](0))
    var tiny = (v.lt(SIMD[DType.float32, W](1e-25))) & (v.gt(SIMD[DType.float32, W](-1e-25)))
    var mask = is_bad | tiny
    return mask.select(SIMD[DType.float32, W](0.0), v)


@always_inline
def sanitize_f64_scalar(x: Float64) -> Float64:
    """Flushes Float64 NaN, +/-Inf, and denormals to +0.0."""
    var bits = bitcast[DType.uint64, 1](x)
    var exp = bits & 0x7FF0000000000000
    if exp == 0x7FF0000000000000 or exp == 0:
        return 0.0
    var ax = -x if x < 0.0 else x
    if ax < 1e-30:
        return 0.0
    return x


@always_inline
def ptr_imm[T: TrivialRegisterPassable](addr: Int) -> Pointer[T, ImmAnyOrigin]:
    """Centralized immutable view over caller-owned AudioArena memory."""
    return Pointer[T, ImmAnyOrigin](unsafe_from_address=addr)


@always_inline
def ptr_mut[T: TrivialRegisterPassable](addr: Int) -> Pointer[T, MutUntrackedOrigin]:
    """Centralized mutable view over caller-owned AudioArena memory."""
    return Pointer[T, MutUntrackedOrigin](unsafe_from_address=addr)


@always_inline
def span_imm[T: TrivialRegisterPassable](addr: Int, length: Int) -> Span[T, ImmAnyOrigin]:
    """Typed immutable Span view over caller-owned AudioArena memory."""
    return Span[T, ImmAnyOrigin](unsafe_ptr=ptr_imm[T](addr), length=length)


@always_inline
def span_mut[T: TrivialRegisterPassable](addr: Int, length: Int) -> Span[T, MutUntrackedOrigin]:
    """Typed mutable Span view over caller-owned AudioArena memory."""
    return Span[T, MutUntrackedOrigin](unsafe_ptr=ptr_mut[T](addr), length=length)


@always_inline
def zero_bytes(addr: Int, nbytes: Int):
    """Zero-initializes a caller memory range using 8-byte / 1-byte stores (zero CRT memset)."""
    if addr == 0 or nbytes <= 0:
        return
    var p = ptr_mut[UInt8](addr)
    var i = 0
    while i + 32 <= nbytes:
        p.unsafe_offset(i).unsafe_store(SIMD[DType.uint8, 32](0))
        i += 32
    while i + 8 <= nbytes:
        p.unsafe_offset(i).unsafe_store(SIMD[DType.uint8, 8](0))
        i += 8
    while i < nbytes:
        p[unsafe_offset=i] = 0
        i += 1


struct AudioArena(Copyable, Movable, TrivialRegisterPassable):
    """Deterministic 64B-aligned bump allocator over a caller-owned contiguous buffer.

    Zero heap calls, zero syscalls, zero exceptions. Ideal for freestanding kernels and RT init.
    """

    var base_addr: Int
    var byte_cap: Int
    var offset: Int

    def __init__(out self, base_addr: Int = 0, byte_cap: Int = 0):
        if base_addr == 0 or byte_cap <= 0:
            self.base_addr = 0
            self.byte_cap = 0
            self.offset = 0
            return
        var aligned = align_up(base_addr, AUDIO_ALIGN)
        var lost = aligned - base_addr
        if lost >= byte_cap:
            self.base_addr = 0
            self.byte_cap = 0
            self.offset = 0
            return
        self.base_addr = aligned
        self.byte_cap = byte_cap - lost
        self.offset = 0

    @always_inline
    def used_bytes(self) -> Int:
        return self.offset

    @always_inline
    def remaining_bytes(self) -> Int:
        return self.byte_cap - self.offset

    @always_inline
    def reset(mut self):
        self.offset = 0

    def alloc_bytes(
        mut self, nbytes: Int, alignment: Int = AUDIO_ALIGN, zero: Bool = True
    ) -> Int:
        """Allocates `nbytes` aligned to `alignment` (power of 2). Returns 0 on OOM/invalid."""
        if self.base_addr == 0 or nbytes <= 0 or alignment <= 0:
            return 0
        var eff_align = alignment if alignment >= AUDIO_ALIGN else AUDIO_ALIGN
        var cur = align_up(self.offset, eff_align)
        var end = cur + nbytes
        if end < cur or end > self.byte_cap:
            return 0
        var addr = self.base_addr + cur
        self.offset = align_up(end, AUDIO_ALIGN)
        if zero:
            zero_bytes(addr, nbytes)
        return addr

    @always_inline
    def alloc_f32(mut self, count: Int, zero: Bool = True) -> Int:
        if count <= 0:
            return 0
        return self.alloc_bytes(count * 4, AUDIO_ALIGN, zero)

    @always_inline
    def alloc_f64(mut self, count: Int, zero: Bool = True) -> Int:
        if count <= 0:
            return 0
        return self.alloc_bytes(count * 8, AUDIO_ALIGN, zero)

    @always_inline
    def alloc_i32(mut self, count: Int, zero: Bool = True) -> Int:
        if count <= 0:
            return 0
        return self.alloc_bytes(count * 4, AUDIO_ALIGN, zero)

    @always_inline
    def alloc_u8(mut self, count: Int, zero: Bool = True) -> Int:
        if count <= 0:
            return 0
        return self.alloc_bytes(count, AUDIO_ALIGN, zero)


struct AudioBlock(Copyable, Movable, TrivialRegisterPassable):
    """Planar SoA 64B-aligned Float32 audio block (`64..256` frames typical, W=8 SIMD friendly)."""

    var channels: Int
    var num_frames: Int
    var stride_floats: Int
    var ch_addrs: StaticTuple[Int, MAX_BLOCK_CH]

    def __init__(out self):
        self.channels = 0
        self.num_frames = 0
        self.stride_floats = 0
        self.ch_addrs = StaticTuple[Int, MAX_BLOCK_CH](fill=0)

    @staticmethod
    def required_bytes(num_frames: Int, channels: Int) -> Int:
        if num_frames <= 0 or channels <= 0 or channels > MAX_BLOCK_CH:
            return 0
        var stride_bytes = align_up(num_frames * 4, AUDIO_ALIGN)
        return channels * stride_bytes + AUDIO_ALIGN

    def init_in_arena(
        mut self, mut arena: AudioArena, num_frames: Int, channels: Int
    ) -> Int32:
        if num_frames <= 0 or num_frames > MAX_BLOCK_FRAMES:
            return PHX_AUD_ERR_INVALID
        if channels <= 0 or channels > MAX_BLOCK_CH:
            return PHX_AUD_ERR_INVALID
        var stride_bytes = align_up(num_frames * 4, AUDIO_ALIGN)
        var base = arena.alloc_bytes(channels * stride_bytes, AUDIO_ALIGN, True)
        if base == 0:
            return PHX_AUD_ERR_OOM
        self.channels = channels
        self.num_frames = num_frames
        self.stride_floats = stride_bytes // 4
        self.ch_addrs = StaticTuple[Int, MAX_BLOCK_CH](fill=0)
        for ch in range(channels):
            self.ch_addrs[ch] = base + ch * stride_bytes
        return PHX_AUD_OK

    @always_inline
    def channel_addr(self, ch: Int) -> Int:
        return self.ch_addrs[ch]

    @always_inline
    def channel_span(self, ch: Int) -> Span[Float32, ImmAnyOrigin]:
        return span_imm[Float32](self.ch_addrs[ch], self.num_frames)

    @always_inline
    def channel_span_mut(self, ch: Int) -> Span[Float32, MutUntrackedOrigin]:
        return span_mut[Float32](self.ch_addrs[ch], self.num_frames)

    def clear(self, frames: Int = -1):
        var n = self.num_frames if frames < 0 or frames > self.num_frames else frames
        for ch in range(self.channels):
            var p = ptr_mut[Float32](self.ch_addrs[ch])
            var i = 0
            while i + AUDIO_SIMD_W <= n:
                p.unsafe_offset(i).unsafe_store(SIMD[DType.float32, AUDIO_SIMD_W](0.0))
                i += AUDIO_SIMD_W
            while i < n:
                p[unsafe_offset=i] = Float32(0.0)
                i += 1

    def copy_from(self, ref src: AudioBlock, frames: Int = -1):
        var n = self.num_frames if frames < 0 or frames > self.num_frames else frames
        if n > src.num_frames:
            n = src.num_frames
        var ch_n = self.channels if self.channels < src.channels else src.channels
        for ch in range(ch_n):
            var sp = ptr_imm[Float32](src.ch_addrs[ch])
            var dp = ptr_mut[Float32](self.ch_addrs[ch])
            var i = 0
            while i + AUDIO_SIMD_W <= n:
                dp.unsafe_offset(i).unsafe_store(sp.unsafe_offset(i).unsafe_load[width=AUDIO_SIMD_W]())
                i += AUDIO_SIMD_W
            while i < n:
                dp[unsafe_offset=i] = sp[unsafe_offset=i]
                i += 1

    def mix_add_gain(self, ref src: AudioBlock, gain: Float32, frames: Int = -1):
        """Accumulates `self += src * gain` across matching channels using W=8 SIMD."""
        var n = self.num_frames if frames < 0 or frames > self.num_frames else frames
        if n > src.num_frames:
            n = src.num_frames
        var ch_n = self.channels if self.channels < src.channels else src.channels
        var gv = SIMD[DType.float32, AUDIO_SIMD_W](gain)
        for ch in range(ch_n):
            var sp = ptr_imm[Float32](src.ch_addrs[ch])
            var dp = ptr_mut[Float32](self.ch_addrs[ch])
            var i = 0
            while i + AUDIO_SIMD_W <= n:
                var dst_v = dp.unsafe_offset(i).unsafe_load[width=AUDIO_SIMD_W]()
                var src_v = sp.unsafe_offset(i).unsafe_load[width=AUDIO_SIMD_W]()
                dp.unsafe_offset(i).unsafe_store(dst_v + src_v * gv)
                i += AUDIO_SIMD_W
            while i < n:
                dp[unsafe_offset=i] = dp[unsafe_offset=i] + sp[unsafe_offset=i] * gain
                i += 1

    def scale_inplace(self, gain: Float32, frames: Int = -1):
        var n = self.num_frames if frames < 0 or frames > self.num_frames else frames
        var gv = SIMD[DType.float32, AUDIO_SIMD_W](gain)
        for ch in range(self.channels):
            var dp = ptr_mut[Float32](self.ch_addrs[ch])
            var i = 0
            while i + AUDIO_SIMD_W <= n:
                dp.unsafe_offset(i).unsafe_store(dp.unsafe_offset(i).unsafe_load[width=AUDIO_SIMD_W]() * gv)
                i += AUDIO_SIMD_W
            while i < n:
                dp[unsafe_offset=i] = dp[unsafe_offset=i] * gain
                i += 1

    def sanitize_inplace(self, frames: Int = -1):
        """Guarantees 0 NaN, 0 Inf, and 0 denormals across every channel using W=8 SIMD."""
        var n = self.num_frames if frames < 0 or frames > self.num_frames else frames
        for ch in range(self.channels):
            var dp = ptr_mut[Float32](self.ch_addrs[ch])
            var i = 0
            while i + AUDIO_SIMD_W <= n:
                var v = dp.unsafe_offset(i).unsafe_load[width=AUDIO_SIMD_W]()
                dp.unsafe_offset(i).unsafe_store(sanitize_f32_simd[AUDIO_SIMD_W](v))
                i += AUDIO_SIMD_W
            while i < n:
                dp[unsafe_offset=i] = sanitize_f32_scalar(dp[unsafe_offset=i])
                i += 1

    def deinterleave_from_f32(self, src_interleaved_addr: Int, frames: Int):
        var n = frames if frames <= self.num_frames else self.num_frames
        if src_interleaved_addr == 0 or n <= 0:
            self.clear(n)
            return
        var src = ptr_imm[Float32](src_interleaved_addr)
        var ch_n = self.channels
        if ch_n == 2:
            var dl = ptr_mut[Float32](self.ch_addrs[0])
            var dr = ptr_mut[Float32](self.ch_addrs[1])
            for i in range(n):
                dl[unsafe_offset=i] = src[unsafe_offset=i * 2]
                dr[unsafe_offset=i] = src[unsafe_offset=i * 2 + 1]
            return
        for ch in range(ch_n):
            var dp = ptr_mut[Float32](self.ch_addrs[ch])
            for i in range(n):
                dp[unsafe_offset=i] = src[unsafe_offset=i * ch_n + ch]

    def interleave_to_f32(self, dst_interleaved_addr: Int, frames: Int):
        var n = frames if frames <= self.num_frames else self.num_frames
        if dst_interleaved_addr == 0 or n <= 0:
            return
        var dst = ptr_mut[Float32](dst_interleaved_addr)
        var ch_n = self.channels
        if ch_n == 2:
            var sl = ptr_imm[Float32](self.ch_addrs[0])
            var sr = ptr_imm[Float32](self.ch_addrs[1])
            for i in range(n):
                dst[unsafe_offset=i * 2] = sl[unsafe_offset=i]
                dst[unsafe_offset=i * 2 + 1] = sr[unsafe_offset=i]
            return
        for i in range(n):
            var base = i * ch_n
            for ch in range(ch_n):
                var sp = ptr_imm[Float32](self.ch_addrs[ch])
                dst[unsafe_offset=base + ch] = sp[unsafe_offset=i]
