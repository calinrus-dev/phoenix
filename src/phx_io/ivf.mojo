"""IVF (AV1/AV2/VP9/VP8) elementary stream container demuxer and muxer."""

from std.benchmark import keep
from phx_core import (
    BufferRef,
    BufferedWriter,
    MappedFile,
    PKT_FLAG_KEYFRAME,
    PKT_FLAG_NONE,
    Packet,
    Rational64,
)
from .bitstream import BitWriter, rd_fourcc, rd_u16_le, rd_u32_le, rd_u64_le


struct IvfInfo(Copyable, Movable):
    var fourcc: String
    var width: Int
    var height: Int
    var timebase: Rational64
    var frame_count: Int

    def __init__(
        out self,
        fourcc: String,
        width: Int,
        height: Int,
        timebase: Rational64,
        frame_count: Int,
    ):
        self.fourcc = fourcc
        self.width = width
        self.height = height
        self.timebase = timebase
        self.frame_count = frame_count


def parse_ivf_header(data_addr: Int, size: Int) raises -> IvfInfo:
    if size < 32:
        raise Error("File too small to be IVF")
    var ptr = Pointer[UInt8, ImmutAnyOrigin](unsafe_from_address=data_addr)
    if rd_fourcc(ptr, 0) != "DKIF":
        raise Error("Invalid IVF magic (expected DKIF)")
    var version = rd_u16_le(ptr, 4)
    if version != 0:
        raise Error("Unsupported IVF version")
    var header_len = Int(rd_u16_le(ptr, 6))
    if header_len < 32 or header_len > size:
        raise Error("Invalid IVF header length")

    var fourcc = rd_fourcc(ptr, 8)
    var width = Int(rd_u16_le(ptr, 12))
    var height = Int(rd_u16_le(ptr, 14))
    var tb_den = Int64(rd_u32_le(ptr, 16))
    var tb_num = Int64(rd_u32_le(ptr, 20))
    var num_frames = Int(rd_u32_le(ptr, 24))
    var tb = Rational64.normalized(tb_num if tb_num > 0 else 1, tb_den if tb_den > 0 else 30)
    return IvfInfo(fourcc, width, height, tb, num_frames)


struct IvfReader(Movable):
    """Demuxes IVF elementary packets into MoQ-ready Packet structs."""

    var file: MappedFile
    var info: IvfInfo
    var cursor: Int
    var obj_idx: UInt64

    def __init__(out self, path: String) raises:
        var f = MappedFile(path)
        var info = parse_ivf_header(f.data_addr, f.size)
        self.file = f^
        self.info = info^
        self.cursor = 32
        self.obj_idx = 0

    def __init__(out self, *, deinit move: Self):
        self.file = move.file^
        self.info = move.info^
        self.cursor = move.cursor
        self.obj_idx = move.obj_idx

    def next_packet(mut self) raises -> Optional[Packet]:
        if self.cursor + 12 > self.file.size:
            return None
        var ptr = self.file.ptr()
        var pkt_sz = Int(rd_u32_le(ptr, self.cursor))
        var pts = Int64(rd_u64_le(ptr, self.cursor + 4))
        var data_start = self.cursor + 12
        if data_start + pkt_sz > self.file.size:
            raise Error("Truncated IVF frame payload")

        var buf = BufferRef(pkt_sz, 64, False)
        var dst = buf.write_ptr()
        for i in range(pkt_sz):
            dst[unsafe_offset=i] = ptr[unsafe_offset=data_start + i]

        var flags = PKT_FLAG_KEYFRAME if self.obj_idx == 0 else PKT_FLAG_NONE
        var pkt = Packet(
            buf^,
            pkt_sz,
            pts=pts,
            dts=pts,
            duration=1,
            timebase=self.info.timebase,
            stream_index=0,
            group_id=0,
            object_id=self.obj_idx,
            flags=flags,
        )
        self.cursor = data_start + pkt_sz
        self.obj_idx += 1
        return pkt^


struct IvfWriter(Movable):
    var writer: BufferedWriter

    def __init__(
        out self,
        path: String,
        fourcc: String,
        width: Int,
        height: Int,
        timebase: Rational64,
        frame_count: Int,
    ) raises:
        if len(fourcc.as_bytes()) != 4:
            raise Error("IVF fourcc must be 4 ASCII bytes")
        var hdr = BitWriter(32)
        hdr.write_ascii("DKIF")
        hdr.write_u16_le(0)
        hdr.write_u16_le(32)
        hdr.write_ascii(fourcc)
        hdr.write_u16_le(UInt16(width))
        hdr.write_u16_le(UInt16(height))
        hdr.write_u32_le(UInt32(timebase.den))
        hdr.write_u32_le(UInt32(timebase.num))
        hdr.write_u32_le(UInt32(frame_count))
        hdr.write_u32_le(0)
        var w = BufferedWriter(path)
        w.write_raw(hdr.data_addr(), hdr.byte_len())
        keep(hdr)
        self.writer = w^

    def __init__(out self, *, deinit move: Self):
        self.writer = move.writer^

    def write_packet(self, ref pkt: Packet) raises:
        var fh = BitWriter(12)
        fh.write_u32_le(UInt32(pkt.byte_len))
        fh.write_u64_le(UInt64(pkt.pts))
        self.writer.write_raw(fh.data_addr(), fh.byte_len())
        keep(fh)
        self.writer.write_raw(pkt.data_addr(), pkt.byte_len)

    def close(mut self) raises:
        self.writer.close()
