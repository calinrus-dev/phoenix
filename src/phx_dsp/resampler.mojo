"""Separable 1D Bilinear and Lanczos3 resample weight tables with pixel-center mapping and 8-wide transposed blocks."""

from std.math import sin

comptime FILTER_BILINEAR: Int32 = 0
comptime FILTER_LANCZOS3: Int32 = 1
comptime PI_F64: Float64 = 3.14159265358979323846
comptime MAX_BLOCK_SPAN: Int = 64


@always_inline
def _sinc(x: Float64) -> Float64:
    var ax = -x if x < 0.0 else x
    if ax < 1e-12:
        return 1.0
    var px = PI_F64 * x
    return sin(px) / px


@always_inline
def _kernel_weight(filter_kind: Int32, d: Float64) -> Float64:
    var ad = -d if d < 0.0 else d
    if filter_kind == FILTER_BILINEAR:
        return (1.0 - ad) if ad < 1.0 else 0.0
    if ad >= 3.0:
        return 0.0
    return _sinc(ad) * _sinc(ad / 3.0)


struct ResamplePlan1D(Copyable, Movable):
    """Precomputed normalized 1D resampling table with pixel-center coordinates.

    Builds BOTH per-pixel weights (for vertical resampling and extreme downscales)
    and 8-pixel-wide transposed SIMD block tables (zero horizontal reduce_add shuffles!).
    """

    var src_len: Int
    var dst_len: Int
    var filter_kind: Int32
    var max_taps: Int
    var starts: List[Int32]
    var counts: List[Int32]
    var weights: List[Float32]

    # Transposed 8-output-pixel SIMD block tables for horizontal resampling:
    # Block b covers output pixels [8*b .. 8*b + 7].
    var has_blocks: Bool
    var num_blocks: Int
    var blk_starts: List[Int32]
    var blk_spans: List[Int32]
    var blk_offsets: List[Int32]
    var blk_weights: List[Float32]

    def __init__(out self):
        self.src_len = 0
        self.dst_len = 0
        self.filter_kind = FILTER_BILINEAR
        self.max_taps = 0
        self.starts = List[Int32]()
        self.counts = List[Int32]()
        self.weights = List[Float32]()
        self.has_blocks = False
        self.num_blocks = 0
        self.blk_starts = List[Int32]()
        self.blk_spans = List[Int32]()
        self.blk_offsets = List[Int32]()
        self.blk_weights = List[Float32]()

    def __init__(
        out self, src_len: Int, dst_len: Int, filter_kind: Int32 = FILTER_BILINEAR
    ) raises:
        if src_len <= 0 or dst_len <= 0:
            raise Error("ResamplePlan1D requires positive src_len and dst_len")
        self.src_len = src_len
        self.dst_len = dst_len
        self.filter_kind = filter_kind

        var base_radius: Float64 = 1.0 if filter_kind == FILTER_BILINEAR else 3.0
        var ratio = Float64(src_len) / Float64(dst_len)
        var blur = ratio if ratio > 1.0 else 1.0
        var support = base_radius * blur
        var raw_taps = Int(2.0 * support) + 2
        if raw_taps < 2:
            raw_taps = 2
        var max_taps = (raw_taps + 3) & ~3
        self.max_taps = max_taps

        self.starts = List[Int32](length=dst_len, fill=0)
        self.counts = List[Int32](length=dst_len, fill=0)
        self.weights = List[Float32](length=dst_len * max_taps, fill=0.0)

        var inv_blur = 1.0 / blur
        for d in range(dst_len):
            var center = (Float64(d) + 0.5) * ratio - 0.5
            var left = Int(center - support)
            if Float64(left) > center - support:
                left -= 1
            var right = Int(center + support) + 1
            if left < 0:
                left = 0
            if right >= src_len:
                right = src_len - 1

            var count = right - left + 1
            if count > max_taps:
                count = max_taps
            if count < 1:
                left = 0
                count = 1

            self.starts[d] = Int32(left)
            self.counts[d] = Int32(count)

            var wsum: Float64 = 0.0
            var base_idx = d * max_taps
            for k in range(count):
                var s_idx = left + k
                var dist = (Float64(s_idx) - center) * inv_blur
                var w = _kernel_weight(filter_kind, dist)
                self.weights[base_idx + k] = Float32(w)
                wsum += w

            if wsum > 1e-12:
                var inv_sum = Float32(1.0 / wsum)
                for k in range(count):
                    self.weights[base_idx + k] *= inv_sum
            else:
                var nearest = Int(center + 0.5)
                if nearest < 0:
                    nearest = 0
                if nearest >= src_len:
                    nearest = src_len - 1
                self.starts[d] = Int32(nearest)
                self.counts[d] = 1
                self.weights[base_idx] = 1.0

        # Build transposed 8-wide SIMD block table when span <= MAX_BLOCK_SPAN.
        var n_blk = dst_len >> 3
        self.num_blocks = n_blk
        self.blk_starts = List[Int32](length=n_blk, fill=0)
        self.blk_spans = List[Int32](length=n_blk, fill=0)
        self.blk_offsets = List[Int32](length=n_blk, fill=0)
        self.blk_weights = List[Float32]()
        self.has_blocks = n_blk > 0

        var cur_off: Int = 0
        for b in range(n_blk):
            var d0 = b * 8
            var s_min = Int(self.starts[d0])
            var s_max = s_min + Int(self.counts[d0])
            for lane in range(1, 8):
                var sl = Int(self.starts[d0 + lane])
                var sr = sl + Int(self.counts[d0 + lane])
                if sl < s_min:
                    s_min = sl
                if sr > s_max:
                    s_max = sr
            var span = s_max - s_min
            if span > MAX_BLOCK_SPAN:
                self.has_blocks = False
                self.blk_weights = List[Float32]()
                break
            self.blk_starts[b] = Int32(s_min)
            self.blk_spans[b] = Int32(span)
            self.blk_offsets[b] = Int32(cur_off)
            for _ in range(span * 8):
                self.blk_weights.append(0.0)
            for lane in range(8):
                var d = d0 + lane
                var st = Int(self.starts[d])
                var cnt = Int(self.counts[d])
                var wb = d * max_taps
                for k in range(cnt):
                    var t = (st + k) - s_min
                    self.blk_weights[cur_off + t * 8 + lane] = self.weights[wb + k]
            cur_off += span * 8
