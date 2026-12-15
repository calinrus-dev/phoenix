"""Freestanding Zero-Heap Partitioned Overlap-Save FFT Convolver (Zero-Latency Head + Non-Uniform Tail).

Implements Gardner-style zero-latency partitioned convolution strictly inside `AudioArena`:
  - Head stage: `head_parts` partitions of size `B` (FFT size `2B`), evaluated every `B` samples
    with **0-sample added algorithmic latency**!
  - Optional non-uniform tail stage (when IR exceeds `4*B` samples): partitions of size `TB = 4*B`
    (FFT size `2*TB`) evaluated every `4*B` samples, yielding exact linear convolution with a
    fraction of the CPU cost on long room/cathedral IRs.
"""

from .arena import (
    AUDIO_ALIGN,
    AUDIO_SIMD_W,
    AudioArena,
    PHX_AUD_ERR_CAPACITY,
    PHX_AUD_ERR_INVALID,
    PHX_AUD_ERR_NOT_READY,
    PHX_AUD_ERR_OOM,
    PHX_AUD_OK,
    align_up,
    sanitize_f32_scalar,
    zero_bytes,
)
from .fft import Radix2Fft

comptime CONV_HEAD_PARTS_NU: Int = 4  # 4 head blocks cover [0..4B) so tail block (size 4B) adds 0 latency!


@always_inline
def _cmul_acc_simd(
    fdl_re_addr: Int,
    fdl_im_addr: Int,
    ir_re_addr: Int,
    ir_im_addr: Int,
    acc_re_addr: Int,
    acc_im_addr: Int,
    n: Int,
):
    """SIMD W=8 complex multiply-accumulate: acc += fdl * ir over `n` frequency bins."""
    var fr = Pointer[Float32, ImmutAnyOrigin](unsafe_from_address=fdl_re_addr)
    var fi = Pointer[Float32, ImmutAnyOrigin](unsafe_from_address=fdl_im_addr)
    var hr = Pointer[Float32, ImmutAnyOrigin](unsafe_from_address=ir_re_addr)
    var hi = Pointer[Float32, ImmutAnyOrigin](unsafe_from_address=ir_im_addr)
    var ar = Pointer[Float32, MutUntrackedOrigin](unsafe_from_address=acc_re_addr)
    var ai = Pointer[Float32, MutUntrackedOrigin](unsafe_from_address=acc_im_addr)
    var i = 0
    while i + AUDIO_SIMD_W <= n:
        var a = fr.unsafe_offset(i).unsafe_load[width=AUDIO_SIMD_W]()
        var b = fi.unsafe_offset(i).unsafe_load[width=AUDIO_SIMD_W]()
        var c = hr.unsafe_offset(i).unsafe_load[width=AUDIO_SIMD_W]()
        var d = hi.unsafe_offset(i).unsafe_load[width=AUDIO_SIMD_W]()
        var cr = ar.unsafe_offset(i).unsafe_load[width=AUDIO_SIMD_W]()
        var ci = ai.unsafe_offset(i).unsafe_load[width=AUDIO_SIMD_W]()
        ar.unsafe_offset(i).unsafe_store(cr + (a * c - b * d))
        ai.unsafe_offset(i).unsafe_store(ci + (a * d + b * c))
        i += AUDIO_SIMD_W
    while i < n:
        var a = fr[unsafe_offset=i]
        var b = fi[unsafe_offset=i]
        var c = hr[unsafe_offset=i]
        var d = hi[unsafe_offset=i]
        ar[unsafe_offset=i] = ar[unsafe_offset=i] + (a * c - b * d)
        ai[unsafe_offset=i] = ai[unsafe_offset=i] + (a * d + b * c)
        i += 1


struct _UniformStage(Copyable, Movable, TrivialRegisterPassable):
    """Single uniform Overlap-Save FFT stage (block size `B`, FFT size `2B`, `num_parts` partitions)."""

    var block_size: Int
    var fft_size: Int
    var num_parts: Int
    var fdl_pos: Int
    var fft: Radix2Fft
    var ir_re_addr: Int     # [num_parts * fft_size]
    var ir_im_addr: Int     # [num_parts * fft_size]
    var fdl_re_addr: Int    # [num_parts * fft_size]
    var fdl_im_addr: Int    # [num_parts * fft_size]
    var in_hist_addr: Int   # [fft_size] (prev B in [0..B-1], cur B in [B..2B-1])
    var acc_re_addr: Int    # [fft_size]
    var acc_im_addr: Int    # [fft_size]

    def __init__(out self):
        self.block_size = 0
        self.fft_size = 0
        self.num_parts = 0
        self.fdl_pos = 0
        self.fft = Radix2Fft()
        self.ir_re_addr = 0
        self.ir_im_addr = 0
        self.fdl_re_addr = 0
        self.fdl_im_addr = 0
        self.in_hist_addr = 0
        self.acc_re_addr = 0
        self.acc_im_addr = 0

    @staticmethod
    def required_bytes(block_size: Int, num_parts: Int) -> Int:
        if block_size <= 0 or num_parts <= 0:
            return 0
        var n = block_size * 2
        var fft_b = Radix2Fft.required_bytes(n)
        var spec_b = align_up(num_parts * n * 4, AUDIO_ALIGN) * 4  # ir_re, ir_im, fdl_re, fdl_im
        var scratch_b = align_up(n * 4, AUDIO_ALIGN) * 3           # in_hist, acc_re, acc_im
        return fft_b + spec_b + scratch_b + AUDIO_ALIGN

    def init_in_arena(
        mut self, mut arena: AudioArena, block_size: Int, num_parts: Int
    ) -> Int32:
        if block_size < 8 or (block_size & (block_size - 1)) != 0 or num_parts <= 0:
            return PHX_AUD_ERR_INVALID
        var n = block_size * 2
        var rc = self.fft.init_in_arena(arena, n)
        if rc != PHX_AUD_OK:
            return rc
        self.ir_re_addr = arena.alloc_f32(num_parts * n, True)
        self.ir_im_addr = arena.alloc_f32(num_parts * n, True)
        self.fdl_re_addr = arena.alloc_f32(num_parts * n, True)
        self.fdl_im_addr = arena.alloc_f32(num_parts * n, True)
        self.in_hist_addr = arena.alloc_f32(n, True)
        self.acc_re_addr = arena.alloc_f32(n, True)
        self.acc_im_addr = arena.alloc_f32(n, True)
        if self.ir_re_addr == 0 or self.acc_im_addr == 0:
            return PHX_AUD_ERR_OOM
        self.block_size = block_size
        self.fft_size = n
        self.num_parts = num_parts
        self.fdl_pos = 0
        return PHX_AUD_OK

    def load_ir_slice(mut self, ir_addr: Int, ir_offset: Int, ir_total_len: Int):
        """Transforms IR slice `[ir_offset .. ir_offset + num_parts*B)` into partitioned spectra."""
        var b = self.block_size
        var n = self.fft_size
        var src = Pointer[Float32, ImmutAnyOrigin](unsafe_from_address=ir_addr)
        var tmp = Pointer[Float32, MutUntrackedOrigin](unsafe_from_address=self.in_hist_addr)
        for p in range(self.num_parts):
            zero_bytes(self.in_hist_addr, n * 4)
            var start = ir_offset + p * b
            for k in range(b):
                var idx = start + k
                if idx < ir_total_len:
                    tmp[unsafe_offset=k] = src[unsafe_offset=idx]
            var off_bytes = p * n * 4
            _ = self.fft.forward_real(
                self.in_hist_addr,
                self.ir_re_addr + off_bytes,
                self.ir_im_addr + off_bytes,
            )
        zero_bytes(self.in_hist_addr, n * 4)
        self.reset_state()

    def reset_state(mut self):
        var n = self.fft_size
        if n <= 0:
            return
        zero_bytes(self.fdl_re_addr, self.num_parts * n * 4)
        zero_bytes(self.fdl_im_addr, self.num_parts * n * 4)
        zero_bytes(self.in_hist_addr, n * 4)
        self.fdl_pos = 0

    def process_block(mut self, in_addr: Int, out_addr: Int, accumulate: Bool):
        """Processes exactly `block_size` samples with 0 added latency (Overlap-Save)."""
        var b = self.block_size
        var n = self.fft_size
        var hist = Pointer[Float32, MutUntrackedOrigin](unsafe_from_address=self.in_hist_addr)
        var src = Pointer[Float32, ImmutAnyOrigin](unsafe_from_address=in_addr)
        # Shift previous B samples to [0..B-1], copy new B samples to [B..2B-1]
        for i in range(b):
            hist[unsafe_offset=i] = hist[unsafe_offset=b + i]
            hist[unsafe_offset=b + i] = src[unsafe_offset=i]

        # Transform window into current FDL slot
        var cur_off = self.fdl_pos * n * 4
        _ = self.fft.forward_real(
            self.in_hist_addr, self.fdl_re_addr + cur_off, self.fdl_im_addr + cur_off
        )

        # Accumulate spectra across all partitions
        zero_bytes(self.acc_re_addr, n * 4)
        zero_bytes(self.acc_im_addr, n * 4)
        var np = self.num_parts
        for p in range(np):
            var slot = self.fdl_pos - p
            if slot < 0:
                slot += np
            _cmul_acc_simd(
                self.fdl_re_addr + slot * n * 4,
                self.fdl_im_addr + slot * n * 4,
                self.ir_re_addr + p * n * 4,
                self.ir_im_addr + p * n * 4,
                self.acc_re_addr,
                self.acc_im_addr,
                n,
            )

        _ = self.fft.inverse_real(self.acc_re_addr, self.acc_im_addr, self.acc_re_addr)
        var y = Pointer[Float32, ImmutAnyOrigin](unsafe_from_address=self.acc_re_addr)
        var dst = Pointer[Float32, MutUntrackedOrigin](unsafe_from_address=out_addr)
        if accumulate:
            for i in range(b):
                dst[unsafe_offset=i] = sanitize_f32_scalar(dst[unsafe_offset=i] + y[unsafe_offset=b + i])
        else:
            for i in range(b):
                dst[unsafe_offset=i] = sanitize_f32_scalar(y[unsafe_offset=b + i])

        self.fdl_pos += 1
        if self.fdl_pos >= np:
            self.fdl_pos = 0


struct PartitionedConvolver(Copyable, Movable, TrivialRegisterPassable):
    """Zero-heap, 0-latency Mono Partitioned FFT Convolver (uniform + optional 4x non-uniform tail).

    Instantiate two for true stereo (L/R) convolution; all memory lives in caller's `AudioArena`.
    """

    var block_size: Int
    var ir_length: Int
    var has_tail: Bool
    var head: _UniformStage
    var tail: _UniformStage
    var tail_in_addr: Int     # [4 * block_size] Float32
    var tail_out_addr: Int    # [4 * block_size] Float32
    var tail_sub_idx: Int     # 0..3 sub-block phase inside current tail block
    var tail_primed: Bool     # True once first 4*B input block has been transformed
    var io_in_addr: Int       # [block_size] staging ring for arbitrary host block sizes
    var io_out_addr: Int      # [block_size] staging output
    var io_fill: Int

    def __init__(out self):
        self.block_size = 0
        self.ir_length = 0
        self.has_tail = False
        self.head = _UniformStage()
        self.tail = _UniformStage()
        self.tail_in_addr = 0
        self.tail_out_addr = 0
        self.tail_sub_idx = 0
        self.tail_primed = False
        self.io_in_addr = 0
        self.io_out_addr = 0
        self.io_fill = 0

    @staticmethod
    def _layout(block_size: Int, max_ir_len: Int, non_uniform: Bool) -> Tuple[Int, Int]:
        var head_cap = (max_ir_len + block_size - 1) // block_size
        if not non_uniform or head_cap <= CONV_HEAD_PARTS_NU:
            return (head_cap if head_cap > 0 else 1, 0)
        var tail_b = block_size * 4
        var rem = max_ir_len - CONV_HEAD_PARTS_NU * block_size
        var tail_parts = (rem + tail_b - 1) // tail_b
        return (CONV_HEAD_PARTS_NU, tail_parts if tail_parts > 0 else 1)

    @staticmethod
    def required_bytes(
        block_size: Int, max_ir_len: Int, non_uniform: Bool = True
    ) -> Int:
        if block_size < 8 or (block_size & (block_size - 1)) != 0 or max_ir_len <= 0:
            return 0
        var lay = PartitionedConvolver._layout(block_size, max_ir_len, non_uniform)
        var head_p = lay[0]
        var tail_p = lay[1]
        var total = _UniformStage.required_bytes(block_size, head_p)
        if tail_p > 0:
            var tb = block_size * 4
            total += _UniformStage.required_bytes(tb, tail_p)
            total += align_up(tb * 4, AUDIO_ALIGN) * 2
        total += align_up(block_size * 4, AUDIO_ALIGN) * 2 + AUDIO_ALIGN
        return total

    def init_in_arena(
        mut self,
        mut arena: AudioArena,
        block_size: Int,
        max_ir_len: Int,
        non_uniform: Bool = True,
    ) -> Int32:
        if block_size < 8 or (block_size & (block_size - 1)) != 0 or max_ir_len <= 0:
            return PHX_AUD_ERR_INVALID
        var lay = PartitionedConvolver._layout(block_size, max_ir_len, non_uniform)
        var head_p = lay[0]
        var tail_p = lay[1]

        var rc = self.head.init_in_arena(arena, block_size, head_p)
        if rc != PHX_AUD_OK:
            return rc
        if tail_p > 0:
            var tb = block_size * 4
            rc = self.tail.init_in_arena(arena, tb, tail_p)
            if rc != PHX_AUD_OK:
                return rc
            self.tail_in_addr = arena.alloc_f32(tb, True)
            self.tail_out_addr = arena.alloc_f32(tb, True)
            if self.tail_in_addr == 0 or self.tail_out_addr == 0:
                return PHX_AUD_ERR_OOM
            self.has_tail = True
        else:
            self.has_tail = False
            self.tail_in_addr = 0
            self.tail_out_addr = 0

        self.io_in_addr = arena.alloc_f32(block_size, True)
        self.io_out_addr = arena.alloc_f32(block_size, True)
        if self.io_in_addr == 0 or self.io_out_addr == 0:
            return PHX_AUD_ERR_OOM
        self.block_size = block_size
        self.ir_length = max_ir_len
        self.tail_sub_idx = 0
        self.tail_primed = False
        self.io_fill = 0
        return PHX_AUD_OK

    def load_ir(mut self, ir_addr: Int, ir_len: Int) -> Int32:
        if self.block_size == 0 or ir_addr == 0 or ir_len <= 0:
            return PHX_AUD_ERR_INVALID
        var eff_len = ir_len if ir_len <= self.ir_length else self.ir_length
        self.head.load_ir_slice(ir_addr, 0, eff_len)
        if self.has_tail:
            var tail_off = CONV_HEAD_PARTS_NU * self.block_size
            self.tail.load_ir_slice(ir_addr, tail_off, eff_len)
            zero_bytes(self.tail_in_addr, self.block_size * 4 * 4)
            zero_bytes(self.tail_out_addr, self.block_size * 4 * 4)
        self.tail_sub_idx = 0
        self.tail_primed = False
        self.io_fill = 0
        return PHX_AUD_OK

    def reset(mut self):
        self.head.reset_state()
        if self.has_tail:
            self.tail.reset_state()
            zero_bytes(self.tail_in_addr, self.block_size * 4 * 4)
            zero_bytes(self.tail_out_addr, self.block_size * 4 * 4)
        self.tail_sub_idx = 0
        self.tail_primed = False
        self.io_fill = 0

    def process_exact_block(mut self, in_addr: Int, out_addr: Int) -> Int32:
        """Processes exactly `block_size` mono Float32 samples with **0-sample added latency**."""
        if self.block_size == 0 or in_addr == 0 or out_addr == 0:
            return PHX_AUD_ERR_NOT_READY
        var b = self.block_size

        # 1. Zero-latency head stage (covers IR [0 .. head_parts*B))
        self.head.process_block(in_addr, out_addr, False)

        # 2. Optional 4x non-uniform tail stage (covers IR [4B .. ir_len)) with 0 added latency!
        if self.has_tail:
            var sub = self.tail_sub_idx
            # Add precomputed tail output sub-block from the previous 4B input block
            if self.tail_primed:
                var dst = Pointer[Float32, MutUntrackedOrigin](unsafe_from_address=out_addr)
                var tout = Pointer[Float32, ImmutAnyOrigin](
                    unsafe_from_address=self.tail_out_addr + sub * b * 4
                )
                for i in range(b):
                    dst[unsafe_offset=i] = sanitize_f32_scalar(dst[unsafe_offset=i] + tout[unsafe_offset=i])

            # Stage current input block into tail accumulator
            var tin = Pointer[Float32, MutUntrackedOrigin](
                unsafe_from_address=self.tail_in_addr + sub * b * 4
            )
            var src = Pointer[Float32, ImmutAnyOrigin](unsafe_from_address=in_addr)
            for i in range(b):
                tin[unsafe_offset=i] = src[unsafe_offset=i]

            sub += 1
            if sub == 4:
                self.tail.process_block(self.tail_in_addr, self.tail_out_addr, False)
                self.tail_primed = True
                sub = 0
            self.tail_sub_idx = sub
        return PHX_AUD_OK

    def process_mono(mut self, in_addr: Int, out_addr: Int, num_frames: Int) -> Int32:
        """Processes any multiple of `block_size` (zero latency); loops sub-blocks cleanly."""
        if self.block_size == 0 or num_frames < 0:
            return PHX_AUD_ERR_INVALID
        if num_frames == 0:
            return PHX_AUD_OK
        var b = self.block_size
        if (num_frames % b) != 0:
            return PHX_AUD_ERR_INVALID
        var pos = 0
        while pos < num_frames:
            var rc = self.process_exact_block(in_addr + pos * 4, out_addr + pos * 4)
            if rc != PHX_AUD_OK:
                return rc
            pos += b
        return PHX_AUD_OK
