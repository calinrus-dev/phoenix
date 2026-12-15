"""Typed DAG validator, algebraic optimizer, memory-domain checker, and --explain / DOT formatter."""

from phx_core import (
    AudioFormat,
    DOMAIN_DEVICE_GPU,
    DOMAIN_HOST_LINEAR,
    PIX_RGB24,
    PIX_RGBA,
    PIX_YUV420P,
    VideoFormat,
    color_matrix_name,
    color_range_name,
    domain_name,
    pixel_format_name,
)
from phx_dsp import (
    AffineRgb3x4,
    BiquadCoeffs,
    FILTER_BILINEAR,
    FILTER_LANCZOS3,
    FusedAudioPlan,
    FusedVideoPlan,
    GammaLut,
    RING_SLOTS,
    STRIP_W,
)
from .ir import (
    OP_CLAMP,
    OP_CROP,
    OP_EQ_HIGHSHELF,
    OP_EQ_LOWSHELF,
    OP_EQ_PEAK,
    OP_GAIN,
    OP_GRADE,
    OP_MEASURE_LUFS,
    OP_SCALE,
    OP_TO_DEVICE,
    OP_TO_HOST,
    OP_TO_RGB,
    OP_TO_YUV420,
    OP_WIDTH,
    PipelineOp,
)


struct CompiledVideoPipeline(Movable):
    """Validated, algebraically optimized, single-stage fused video execution plan."""

    var input_format: VideoFormat
    var input_w: Int
    var input_h: Int
    var output_format: VideoFormat
    var output_w: Int
    var output_h: Int
    var plan: FusedVideoPlan
    var stage_count_raw: Int
    var affine_collapsed_count: Int
    var crop_folded_zero_copy: Bool
    var fast_int16_rgb_only: Bool
    var uses_gpu: Bool
    var opt_log: List[String]
    var edge_log: List[String]

    def __init__(
        out self,
        input_format: VideoFormat,
        input_w: Int,
        input_h: Int,
        output_format: VideoFormat,
        output_w: Int,
        output_h: Int,
        var plan: FusedVideoPlan,
        stage_count_raw: Int,
        affine_collapsed_count: Int,
        crop_folded_zero_copy: Bool,
        fast_int16_rgb_only: Bool,
        uses_gpu: Bool,
        var opt_log: List[String],
        var edge_log: List[String],
    ):
        self.input_format = input_format
        self.input_w = input_w
        self.input_h = input_h
        self.output_format = output_format
        self.output_w = output_w
        self.output_h = output_h
        self.plan = plan^
        self.stage_count_raw = stage_count_raw
        self.affine_collapsed_count = affine_collapsed_count
        self.crop_folded_zero_copy = crop_folded_zero_copy
        self.fast_int16_rgb_only = fast_int16_rgb_only
        self.uses_gpu = uses_gpu
        self.opt_log = opt_log^
        self.edge_log = edge_log^

    def format_explain(self) -> String:
        var out = String("=== Phoenix Compiled Video Pipeline (--explain) ===\n")
        out += (
            "Input:  "
            + String(self.input_w)
            + "x"
            + String(self.input_h)
            + " "
            + self.input_format.describe()
            + "\n"
        )
        out += (
            "Output: "
            + String(self.output_w)
            + "x"
            + String(self.output_h)
            + " "
            + self.output_format.describe()
            + "\n"
        )
        out += "\nValidated Typed Edges:\n"
        for i in range(len(self.edge_log)):
            out += "  " + self.edge_log[i] + "\n"
        out += "\nOptimizer Passes:\n"
        for i in range(len(self.opt_log)):
            out += "  [+] " + self.opt_log[i] + "\n"
        var ring_kb = (
            (RING_SLOTS * self.output_w * 12) // 1024 if self.plan.do_scale else 0
        )
        var l1_kb = (STRIP_W * 2 * 3 * 4) // 1024
        out += "\nMemory Allocation Budget:\n"
        out += "  Intermediate full-frame buffers: 0 B\n"
        out += "  L1 strip working set / thread:   " + String(l1_kb) + " KiB (fits 32 KiB E-core L1d)\n"
        if self.plan.do_scale:
            out += (
                "  Sliding-window ring / thread:    "
                + String(ring_kb)
                + " KiB ("
                + String(RING_SLOTS)
                + " horizontal-scaled rows)\n"
            )
        if self.uses_gpu:
            out += "  Kernel dispatch:                 CUDA/NVRTC Fused GPU Pipeline (DeviceGPU VRAM)\n"
        elif self.fast_int16_rgb_only:
            out += "  Kernel dispatch:                 Tier-2 Int16 AVX2 fixed-point (Q6/Q7 -> Q5)\n"
        else:
            out += (
                "  Kernel dispatch:                 Single-pass FusedVideoPlan ("
                + String(self.stage_count_raw)
                + " logical ops -> 1 DRAM pass)\n"
            )
        return out

    def format_dot(self) -> String:
        var out = String("digraph phoenix_video {\n  rankdir=LR;\n")
        out += '  src [label="Input\\n' + String(self.input_w) + "x" + String(self.input_h) + "\\n" + self.input_format.describe() + '"];\n'
        out += '  fused [shape=box, style=filled, fillcolor="#e8f4ff", label="FusedVideoStage\\n' + String(self.stage_count_raw) + ' ops -> 1 pass\\n0 B intermediates"];\n'
        out += '  dst [label="Output\\n' + String(self.output_w) + "x" + String(self.output_h) + "\\n" + self.output_format.describe() + '"];\n'
        out += "  src -> fused -> dst;\n}\n"
        return out


def compile_video_pipeline(
    input_format: VideoFormat,
    input_w: Int,
    input_h: Int,
    ref ops: List[PipelineOp],
    require_host_output: Bool = True,
) raises -> CompiledVideoPipeline:
    """Validates color/memory domains and fuses a video op sequence into one FusedVideoPlan."""
    var cur_fmt = input_format
    var cur_w = input_w
    var cur_h = input_h
    var ran_gpu_op = False
    var ran_host_op = False

    var crop_x: Int = 0
    var crop_y: Int = 0
    var crop_w: Int = input_w
    var crop_h: Int = input_h
    var crop_folded = False

    var src_matrix = input_format.color_matrix
    var src_range = input_format.color_range
    var dst_matrix = input_format.color_matrix
    var dst_range = input_format.color_range

    var affine = AffineRgb3x4.identity()
    var affine_count = 0
    var gamma: Float32 = 1.0
    var clamp_min: Float32 = 0.0
    var clamp_max: Float32 = 1.0
    var seen_nonlinear_barrier = False

    var filter_kind: Int32 = FILTER_BILINEAR
    var out_w = input_w
    var out_h = input_h

    var opt_log = List[String]()
    var edge_log = List[String]()
    edge_log.append(
        "[0] input -> " + String(cur_w) + "x" + String(cur_h) + " " + cur_fmt.describe()
    )

    for i in range(len(ops)):
        var op = ops[i].copy()
        if op.is_audio_op():
            raise Error(
                "Type error at stage '" + op.name + "': audio op cannot be applied to a video stream"
            )

        if op.kind == OP_TO_DEVICE:
            cur_fmt.domain = DOMAIN_DEVICE_GPU
            edge_log.append("[" + String(i + 1) + "] to_device -> " + cur_fmt.describe())
            continue
        if op.kind == OP_TO_HOST:
            cur_fmt.domain = DOMAIN_HOST_LINEAR
            edge_log.append("[" + String(i + 1) + "] to_host -> " + cur_fmt.describe())
            continue

        # Track compute execution domain (ops may run in HostLinear CPU SIMD or DeviceGPU CUDA).
        if cur_fmt.domain == DOMAIN_DEVICE_GPU:
            if ran_host_op:
                raise Error(
                    "MemoryDomain error at stage '"
                    + op.name
                    + "': cannot mix CPU and GPU compute ops in a single fused stage without an explicit split"
                )
            ran_gpu_op = True
        elif cur_fmt.domain == DOMAIN_HOST_LINEAR:
            if ran_gpu_op:
                raise Error(
                    "MemoryDomain error at stage '"
                    + op.name
                    + "': cannot mix GPU and CPU compute ops in a single fused stage"
                )
            ran_host_op = True
        else:
            raise Error(
                "MemoryDomain error at stage '"
                + op.name
                + "': unsupported compute domain "
                + domain_name(cur_fmt.domain)
            )

        if op.kind == OP_CROP:
            if cur_fmt.pixel_format == PIX_YUV420P:
                if (op.i0 & 1) != 0 or (op.i1 & 1) != 0 or (op.i2 & 1) != 0 or (op.i3 & 1) != 0:
                    raise Error(
                        "Chroma phase error at crop(): YUV420p zero-copy crop requires even x, y, w, h"
                    )
            if op.i0 < 0 or op.i1 < 0 or op.i2 <= 0 or op.i3 <= 0 or op.i0 + op.i2 > cur_w or op.i1 + op.i3 > cur_h:
                raise Error("Bounds error at crop(): region exceeds current frame dimensions")
            crop_x += op.i0
            crop_y += op.i1
            crop_w = op.i2
            crop_h = op.i3
            cur_w = op.i2
            cur_h = op.i3
            out_w = cur_w
            out_h = cur_h
            crop_folded = True
            opt_log.append(
                "crop(" + String(crop_x) + "," + String(crop_y) + "," + String(crop_w) + "x" + String(crop_h)
                + ") folded into zero-copy plane pointer view (0 B allocated)"
            )
        elif op.kind == OP_TO_RGB:
            if not cur_fmt.is_yuv():
                raise Error("Color domain error at " + op.name + "(): input edge is already " + pixel_format_name(cur_fmt.pixel_format))
            src_matrix = op.matrix
            src_range = op.color_range
            var dom = cur_fmt.domain
            cur_fmt = VideoFormat.rgba_srgb(dom) if op.target_pix_fmt == PIX_RGBA else VideoFormat.rgb24_srgb(dom)
        elif op.kind == OP_GRADE:
            if not cur_fmt.is_rgb():
                raise Error(
                    "Color domain error at grade(): RGB grading cannot run on raw "
                    + pixel_format_name(cur_fmt.pixel_format)
                    + " — insert to_rgb(matrix=bt709, range=limited) first"
                )
            if seen_nonlinear_barrier:
                raise Error(
                    "Algebraic barrier: linear grade() after clamp()/gamma requires separate stage (combine linear ops before gamma/clamp)"
                )
            var step_aff = AffineRgb3x4.from_grade(
                Float32(op.f0), Float32(op.f1), Float32(op.f2)
            )
            if not step_aff.is_identity:
                affine = affine.compose(step_aff)
                affine_count += 1
            if op.f3 < 0.999999 or op.f3 > 1.000001:
                gamma = gamma * Float32(op.f3)
                seen_nonlinear_barrier = True
        elif op.kind == OP_CLAMP:
            if not cur_fmt.is_rgb():
                raise Error("Color domain error at clamp(): requires RGB domain")
            clamp_min = Float32(op.f0)
            clamp_max = Float32(op.f1)
            seen_nonlinear_barrier = True
        elif op.kind == OP_SCALE:
            if cur_fmt.pixel_format == PIX_YUV420P and ((op.i0 & 1) != 0 or (op.i1 & 1) != 0):
                raise Error("scale() on YUV420p requires even output width and height")
            out_w = op.i0
            out_h = op.i1
            cur_w = out_w
            cur_h = out_h
            filter_kind = op.filter_kind
        elif op.kind == OP_TO_YUV420:
            if not cur_fmt.is_rgb():
                raise Error("Color domain error at to_yuv420(): input edge must be RGB")
            if (cur_w & 1) != 0 or (cur_h & 1) != 0:
                raise Error("to_yuv420() requires even dimensions")
            dst_matrix = op.matrix
            dst_range = op.color_range
            var dom = cur_fmt.domain
            cur_fmt = VideoFormat.yuv420p_bt709(dst_range, domain=dom)
            cur_fmt.color_matrix = dst_matrix

        edge_log.append(
            "[" + String(i + 1) + "] " + op.name + " -> " + String(cur_w) + "x" + String(cur_h) + " " + cur_fmt.describe()
        )

    # Enforce strict explicit MemoryDomain invariant at host sinks: never silently insert PCIe download!
    if require_host_output and cur_fmt.domain != DOMAIN_HOST_LINEAR:
        raise Error(
            "MemoryDomain error: output edge remains in "
            + domain_name(cur_fmt.domain)
            + " but host sink requires HostLinear — implicit PCIe transfer is forbidden; insert to_host() explicitly"
        )

    if affine_count >= 2:
        opt_log.append(
            String(affine_count)
            + " adjacent unclamped linear RGB ops collapsed into 1 AffineRgb3x4 matrix"
        )
    if gamma < 0.999999 or gamma > 1.000001 or clamp_min > 0.0 or clamp_max < 1.0:
        if ran_gpu_op:
            opt_log.append("Non-linear gamma/clamp fused into GPU CUDA SFU pipeline (zero LUT)")
        else:
            opt_log.append("Non-linear gamma/clamp fused as register-resident AVX2 degree-4 Chebyshev SIMD polynomial (0 B LUT)")

    var fast_int16_rgb_only = (
        (not ran_gpu_op)
        and cur_fmt.pixel_format == PIX_RGB24
        and affine.is_identity
        and not seen_nonlinear_barrier
        and (crop_w == out_w)
        and (crop_h == out_h)
    )
    if ran_gpu_op:
        opt_log.append(
            "Dispatched CUDA/NVRTC Fused GPU Pipeline ("
            + String(len(ops))
            + " stages fused on DeviceGPU VRAM)"
        )
    elif fast_int16_rgb_only:
        opt_log.append(
            "Dispatched Tier-2 overflow-proof Int16 AVX2 YUV420p->RGB24 kernel ("
            + color_matrix_name(src_matrix)
            + "/"
            + color_range_name(src_range)
            + ")"
        )
    else:
        opt_log.append(
            "Fused "
            + String(len(ops))
            + " logical stages into 1 single-pass FusedVideoPlan (0 intermediate full frames)"
        )

    var plan = FusedVideoPlan(
        crop_x,
        crop_y,
        crop_w,
        crop_h,
        out_w,
        out_h,
        src_matrix,
        src_range,
        dst_matrix,
        dst_range,
        cur_fmt.pixel_format,
        filter_kind,
        affine,
        GammaLut(gamma, clamp_min, clamp_max),
    )

    return CompiledVideoPipeline(
        input_format,
        input_w,
        input_h,
        cur_fmt,
        out_w,
        out_h,
        plan^,
        len(ops),
        affine_count,
        crop_folded,
        fast_int16_rgb_only,
        ran_gpu_op,
        opt_log^,
        edge_log^,
    )


struct CompiledAudioPipeline(Movable):
    var input_format: AudioFormat
    var plan: FusedAudioPlan
    var stage_count_raw: Int
    var opt_log: List[String]

    def __init__(
        out self,
        input_format: AudioFormat,
        plan: FusedAudioPlan,
        stage_count_raw: Int,
        var opt_log: List[String],
    ):
        self.input_format = input_format
        self.plan = plan
        self.stage_count_raw = stage_count_raw
        self.opt_log = opt_log^

    def format_explain(self) -> String:
        var out = String("=== Phoenix Compiled Audio Pipeline (--explain) ===\n")
        out += "Format: " + self.input_format.describe() + "\n"
        out += "Stages: " + String(self.stage_count_raw) + " logical ops -> 1 single-pass Float64-state SIMD loop\n"
        for i in range(len(self.opt_log)):
            out += "  [+] " + self.opt_log[i] + "\n"
        out += "Memory Allocation Budget:\n"
        out += "  Intermediate audio buffers: 0 B (in-register Float64 biquad cascade + BS.1770-4 side-tap)\n"
        return out


def compile_audio_pipeline(
    input_format: AudioFormat, ref ops: List[PipelineOp]
) raises -> CompiledAudioPipeline:
    var total_gain_db: Float64 = 0.0
    var width: Float64 = 1.0
    var measure_lufs = False
    var biquads = List[BiquadCoeffs]()
    var opt_log = List[String]()
    var gain_ops = 0
    var sr = Float64(input_format.sample_rate)

    for i in range(len(ops)):
        var op = ops[i].copy()
        if not op.is_audio_op():
            raise Error("Type error at stage '" + op.name + "': video op cannot run on an audio stream")
        if op.kind == OP_GAIN:
            total_gain_db += op.f0
            gain_ops += 1
        elif op.kind == OP_EQ_LOWSHELF:
            biquads.append(BiquadCoeffs.low_shelf(sr, op.f0, op.f1, op.f2))
        elif op.kind == OP_EQ_PEAK:
            biquads.append(BiquadCoeffs.peaking(sr, op.f0, op.f1, op.f2))
        elif op.kind == OP_EQ_HIGHSHELF:
            biquads.append(BiquadCoeffs.high_shelf(sr, op.f0, op.f1, op.f2))
        elif op.kind == OP_WIDTH:
            width *= op.f0
        elif op.kind == OP_MEASURE_LUFS:
            measure_lufs = True

    if gain_ops >= 2:
        opt_log.append(String(gain_ops) + " gain stages collapsed algebraically into 1 multiplier")
    opt_log.append(
        "Fused "
        + String(len(biquads))
        + " Float64 Transposed Direct Form II biquads + width + BS.1770-4 metering into 1 memory pass"
    )

    var plan = FusedAudioPlan(total_gain_db, width, measure_lufs)
    for i in range(len(biquads)):
        if plan.add_biquad(biquads[i]) != 0:
            raise Error("FusedAudioPlan exceeded MAX_BIQUADS (8)")

    return CompiledAudioPipeline(input_format, plan, len(ops), opt_log^)
