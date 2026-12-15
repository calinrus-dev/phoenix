"""Separable 1D Bilinear and Lanczos3 resample weight tables with pixel-center mapping."""

from std.math import cos, sin

comptime FILTER_BILINEAR: Int32 = 0
comptime FILTER_LANCZOS3: Int32 = 1
comptime PI_F64: Float64 = 3.14159265358979323846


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
    # Lanczos3 (support radius 3.0)
    if ad >= 3.0:
        return 0.0
    return _sinc(ad) * _sinc(ad / 3.0)


struct ResamplePlan1D(Copyable, Movable):
    """Precomputed normalized 1D resampling table matching pixel-center coordinates.

    Maps destination sample `dst` to `src = (dst + 0.5) * (src_len / dst_len) - 0.5`
    (exact zimg / swscale convention) and scales filter support during downscaling
    to suppress aliasing.
    """

    var src_len: Int
    var dst_len: Int
    var filter_kind: Int32
    var max_taps: Int
    var starts: List[Int32]
    var counts: List[Int32]
    var weights: List[Float32]

    def __init__(out self):
        self.src_len = 0
        self.dst_len = 0
        self.filter_kind = FILTER_BILINEAR
        self.max_taps = 0
        self.starts = List[Int32]()
        self.counts = List[Int32]()
        self.weights = List[Float32]()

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
        # Pad max_taps to multiple of 4 (4, 8, 12, 16, ...) for tight branchless SIMD FIR.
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
