"""MoQ-ready coded Packet struct with group/object framing and exact timestamps."""

from .buffer import BufferRef
from .rational import Rational64

comptime PKT_FLAG_NONE: UInt32 = 0
comptime PKT_FLAG_KEYFRAME: UInt32 = 1 << 0
comptime PKT_FLAG_DISCARDABLE: UInt32 = 1 << 1
comptime PKT_FLAG_CORRUPT: UInt32 = 1 << 2


struct Packet(Copyable, Movable):
    """Refcounted coded bitstream packet structurally ready for Media over QUIC (MoQ)."""

    var stream_index: Int32
    var group_id: UInt64
    var object_id: UInt64
    var pts: Int64
    var dts: Int64
    var duration: Int64
    var timebase: Rational64
    var flags: UInt32
    var payload: BufferRef
    var byte_offset: Int
    var byte_len: Int

    def __init__(
        out self,
        var payload: BufferRef,
        byte_len: Int,
        pts: Int64 = 0,
        dts: Int64 = 0,
        duration: Int64 = 0,
        timebase: Rational64 = Rational64(1, 90000),
        stream_index: Int32 = 0,
        group_id: UInt64 = 0,
        object_id: UInt64 = 0,
        flags: UInt32 = PKT_FLAG_NONE,
        byte_offset: Int = 0,
    ):
        self.stream_index = stream_index
        self.group_id = group_id
        self.object_id = object_id
        self.pts = pts
        self.dts = dts
        self.duration = duration
        self.timebase = timebase
        self.flags = flags
        self.payload = payload^
        self.byte_offset = byte_offset
        self.byte_len = byte_len

    def __init__(out self, *, copy: Self):
        self.stream_index = copy.stream_index
        self.group_id = copy.group_id
        self.object_id = copy.object_id
        self.pts = copy.pts
        self.dts = copy.dts
        self.duration = copy.duration
        self.timebase = copy.timebase
        self.flags = copy.flags
        self.payload = copy.payload.copy()
        self.byte_offset = copy.byte_offset
        self.byte_len = copy.byte_len

    def __init__(out self, *, deinit move: Self):
        self.stream_index = move.stream_index
        self.group_id = move.group_id
        self.object_id = move.object_id
        self.pts = move.pts
        self.dts = move.dts
        self.duration = move.duration
        self.timebase = move.timebase
        self.flags = move.flags
        self.payload = move.payload^
        self.byte_offset = move.byte_offset
        self.byte_len = move.byte_len

    @always_inline
    def is_keyframe(self) -> Bool:
        return (self.flags & PKT_FLAG_KEYFRAME) != 0

    @always_inline
    def is_discardable(self) -> Bool:
        return (self.flags & PKT_FLAG_DISCARDABLE) != 0

    @always_inline
    def data_addr(self) -> Int:
        return self.payload.data_addr() + self.byte_offset
