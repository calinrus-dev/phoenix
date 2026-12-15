"""Typed Media DAG IR for Phoenix pipelines (zero heap vtables, explicit color & memory domains)."""

from phx_core import (
    MATRIX_BT709,
    PIX_RGB24,
    PIX_YUV420P,
    RANGE_LIMITED,
)
from phx_dsp import FILTER_BILINEAR

comptime OP_CROP: Int32 = 1
comptime OP_TO_RGB: Int32 = 2
comptime OP_GRADE: Int32 = 3
comptime OP_CLAMP: Int32 = 4
comptime OP_SCALE: Int32 = 5
comptime OP_TO_YUV420: Int32 = 6
comptime OP_TO_DEVICE: Int32 = 7
comptime OP_TO_HOST: Int32 = 8

comptime OP_GAIN: Int32 = 20
comptime OP_EQ_LOWSHELF: Int32 = 21
comptime OP_EQ_PEAK: Int32 = 22
comptime OP_EQ_HIGHSHELF: Int32 = 23
comptime OP_WIDTH: Int32 = 24
comptime OP_MEASURE_LUFS: Int32 = 25


struct PipelineOp(Copyable, Movable):
    """Compact tagged pipeline operation node parsed from CLI `|>` or `.phx` DAG scripts."""

    var kind: Int32
    var name: String
    # Integer params (crop x/y/w/h, scale w/h, matrix, range, pix_fmt, filter_kind)
    var i0: Int
    var i1: Int
    var i2: Int
    var i3: Int
    var matrix: Int32
    var color_range: Int32
    var target_pix_fmt: Int32
    var filter_kind: Int32
    # Float params (grade gain/bias/contrast/gamma, clamp min/max, audio db/freq/q/width)
    var f0: Float64
    var f1: Float64
    var f2: Float64
    var f3: Float64

    def __init__(out self, kind: Int32, name: String):
        self.kind = kind
        self.name = name
        self.i0 = 0
        self.i1 = 0
        self.i2 = 0
        self.i3 = 0
        self.matrix = MATRIX_BT709
        self.color_range = RANGE_LIMITED
        self.target_pix_fmt = PIX_RGB24
        self.filter_kind = FILTER_BILINEAR
        self.f0 = 1.0
        self.f1 = 0.0
        self.f2 = 1.0
        self.f3 = 1.0

    @always_inline
    def is_audio_op(self) -> Bool:
        return self.kind >= 20


struct OutputBranch(Copyable, Movable):
    """One resolved input -> ops -> output pipeline branch (supports .phx fan-out)."""

    var branch_name: String
    var input_path: String
    var output_path: String
    var ops: List[PipelineOp]

    def __init__(
        out self,
        branch_name: String,
        input_path: String,
        output_path: String,
        var ops: List[PipelineOp],
    ):
        self.branch_name = branch_name
        self.input_path = input_path
        self.output_path = output_path
        self.ops = ops^
