"""Clean-room Mojo 1.2 RAII Video Codecs: AV1 (dav1d / SVT-AV1) and H.264 (OpenH264)."""

from std.benchmark import keep
from phx_core import (
    BufferRef,
    CHROMA_LEFT,
    DOMAIN_HOST_LINEAR,
    MATRIX_BT2020,
    MATRIX_BT601,
    MATRIX_BT709,
    PHX_CODEC_AGAIN,
    PHX_CODEC_EOF,
    PHX_CODEC_OK,
    PHX_CODEC_UNAVAIL,
    PIX_YUV420P,
    PKT_FLAG_KEYFRAME,
    PKT_FLAG_NONE,
    PRIMARIES_BT2020,
    PRIMARIES_BT601_625,
    PRIMARIES_BT709,
    Packet,
    RANGE_LIMITED,
    Rational64,
    TRANSFER_BT709,
    VideoFormat,
    VideoFrame,
    copy_bytes,
    pal_av1dec_close,
    pal_av1dec_open,
    pal_av1dec_receive,
    pal_av1dec_send,
    pal_av1enc_close,
    pal_av1enc_flush,
    pal_av1enc_header,
    pal_av1enc_open,
    pal_av1enc_receive,
    pal_av1enc_send,
    pal_h264dec_close,
    pal_h264dec_decode,
    pal_h264dec_flush,
    pal_h264dec_open,
    pal_h264enc_close,
    pal_h264enc_encode,
    pal_h264enc_open,
)


def _format_from_matrix(matrix: Int32, color_range: Int32) -> VideoFormat:
    var pri = PRIMARIES_BT709
    if matrix == MATRIX_BT601:
        pri = PRIMARIES_BT601_625
    elif matrix == MATRIX_BT2020:
        pri = PRIMARIES_BT2020
    return VideoFormat(
        PIX_YUV420P,
        matrix,
        TRANSFER_BT709,
        pri,
        color_range,
        CHROMA_LEFT,
        DOMAIN_HOST_LINEAR,
    )


def _copy_decoded_frame(
    ref raw_slots: List[Int64], timebase: Rational64
) raises -> VideoFrame:
    """Copies C PhxDecodedVideoFrame (72B, 9 Int64 slots) into an owned 64B-aligned VideoFrame."""
    var p_i32 = Pointer[Int32, ImmutAnyOrigin](
        unsafe_from_address=Int(raw_slots.unsafe_ptr())
    )
    var w = Int(p_i32[unsafe_offset=0])
    var h = Int(p_i32[unsafe_offset=1])
    var mat = p_i32[unsafe_offset=3]
    var rng = p_i32[unsafe_offset=4]
    var pts = raw_slots[3]
    var y_stride = Int(p_i32[unsafe_offset=8])
    var u_stride = Int(p_i32[unsafe_offset=9])
    var v_stride = Int(p_i32[unsafe_offset=10])
    var y_addr = Int(raw_slots[6])
    var u_addr = Int(raw_slots[7])
    var v_addr = Int(raw_slots[8])
    keep(raw_slots)

    var fmt = _format_from_matrix(mat, rng)
    var frame = VideoFrame(fmt, w, h, pts=pts, timebase=timebase)
    var dst_y = frame.plane_addr(0)
    var dst_u = frame.plane_addr(1)
    var dst_v = frame.plane_addr(2)

    for row in range(h):
        copy_bytes(dst_y + row * frame.p0.stride, y_addr + row * y_stride, w)
    var cw = w // 2
    var ch = h // 2
    for row in range(ch):
        copy_bytes(dst_u + row * frame.p1.stride, u_addr + row * u_stride, cw)
        copy_bytes(dst_v + row * frame.p2.stride, v_addr + row * v_stride, cw)
    keep(frame)
    return frame^


def _copy_encoded_packet(
    ref raw_slots: List[Int64],
    timebase: Rational64,
    group_id: UInt64,
    object_id: UInt64,
) raises -> Packet:
    """Copies C PhxEncodedPacket (40B, 5 Int64 slots) into an owned refcounted Packet."""
    var data_addr = Int(raw_slots[0])
    var p_u32 = Pointer[UInt32, ImmutAnyOrigin](
        unsafe_from_address=Int(raw_slots.unsafe_ptr())
    )
    var sz = Int(p_u32[unsafe_offset=2])
    var pts = raw_slots[2]
    var dts = raw_slots[3]
    var is_kf = p_u32[unsafe_offset=8] != 0
    keep(raw_slots)

    var buf = BufferRef(sz if sz > 0 else 1)
    if sz > 0 and data_addr != 0:
        copy_bytes(buf.data_addr(), data_addr, sz)
    var flags = PKT_FLAG_KEYFRAME if is_kf else PKT_FLAG_NONE
    return Packet(
        buf^,
        sz,
        pts=pts,
        dts=dts,
        duration=1,
        timebase=timebase,
        stream_index=0,
        group_id=group_id,
        object_id=object_id,
        flags=flags,
    )


# ==================== AV1 Decoder (dav1d) ====================


struct Av1Decoder(Movable):
    """RAII AV1 video decoder backed by libdav1d (BSD-2-Clause)."""

    var handle: Int
    var timebase: Rational64

    def __init__(
        out self, threads: Int = 0, timebase: Rational64 = Rational64(1, 90000)
    ) raises:
        var h = pal_av1dec_open(Int32(threads))
        if h == 0:
            raise Error("Failed to initialize AV1 decoder (libdav1d unavailable or init error)")
        self.handle = h
        self.timebase = timebase

    def __init__(out self, *, deinit move: Self):
        self.handle = move.handle
        self.timebase = move.timebase

    def __deinit__(deinit self):
        pal_av1dec_close(self.handle)

    def send_packet(self, data_addr: Int, byte_len: Int, pts: Int64) raises -> Bool:
        """Returns True if consumed, False if caller must drain via receive_frame() first."""
        var rc = pal_av1dec_send(self.handle, data_addr, UInt32(byte_len), pts)
        if rc == PHX_CODEC_OK:
            return True
        if rc == PHX_CODEC_AGAIN:
            return False
        raise Error("AV1 decoder rejected packet (code=" + String(rc) + ")")

    def receive_frame(self) raises -> Optional[VideoFrame]:
        var slots = List[Int64](length=9, fill=0)
        var rc = pal_av1dec_receive(self.handle, Int(slots.unsafe_ptr()))
        if rc == PHX_CODEC_AGAIN or rc == PHX_CODEC_EOF:
            keep(slots)
            return None
        if rc != PHX_CODEC_OK:
            keep(slots)
            raise Error("AV1 decoder failed during picture decode (code=" + String(rc) + ")")
        return _copy_decoded_frame(slots, self.timebase)


# ==================== AV1 Encoder (SVT-AV1) ====================


struct Av1Encoder(Movable):
    """RAII AV1 video encoder backed by libSvtAv1Enc (BSD-3-Clause)."""

    var handle: Int
    var timebase: Rational64
    var group_id: UInt64
    var object_id: UInt64

    def __init__(
        out self,
        width: Int,
        height: Int,
        fps_num: Int = 30,
        fps_den: Int = 1,
        preset: Int = 8,
        crf: Int = 32,
        keyint: Int = 60,
        threads: Int = 0,
        color_matrix: Int32 = MATRIX_BT709,
        color_range: Int32 = RANGE_LIMITED,
    ) raises:
        var h = pal_av1enc_open(
            Int32(width),
            Int32(height),
            Int32(fps_num),
            Int32(fps_den),
            Int32(preset),
            Int32(crf),
            Int32(keyint),
            Int32(threads),
            color_matrix,
            color_range,
        )
        if h == 0:
            raise Error("Failed to initialize AV1 encoder (libSvtAv1Enc unavailable or invalid config)")
        self.handle = h
        self.timebase = Rational64(Int64(fps_den), Int64(fps_num))
        self.group_id = 0
        self.object_id = 0

    def __init__(out self, *, deinit move: Self):
        self.handle = move.handle
        self.timebase = move.timebase
        self.group_id = move.group_id
        self.object_id = move.object_id

    def __deinit__(deinit self):
        pal_av1enc_close(self.handle)

    def stream_header(self) raises -> List[UInt8]:
        """Returns the Sequence Header OBU bytes needed to synthesize MP4 `av1C`."""
        var out_ptr = List[Int64](length=1, fill=0)
        var out_sz = List[UInt32](length=1, fill=0)
        var rc = pal_av1enc_header(
            self.handle, Int(out_ptr.unsafe_ptr()), Int(out_sz.unsafe_ptr())
        )
        var addr = Int(out_ptr[0])
        var sz = Int(out_sz[0])
        keep(out_ptr)
        keep(out_sz)
        if rc != PHX_CODEC_OK or addr == 0 or sz <= 0:
            raise Error("Failed to fetch SVT-AV1 stream header OBU")
        var hdr = List[UInt8](length=sz, fill=0)
        copy_bytes(Int(hdr.unsafe_ptr()), addr, sz)
        return hdr^

    def send_frame(self, ref frame: VideoFrame, pts: Int64) raises:
        if frame.format.pixel_format != PIX_YUV420P:
            raise Error("AV1 encoder requires YUV420p input frame")
        var rc = pal_av1enc_send(
            self.handle,
            frame.plane_addr(0),
            Int32(frame.p0.stride),
            frame.plane_addr(1),
            Int32(frame.p1.stride),
            frame.plane_addr(2),
            Int32(frame.p2.stride),
            pts,
        )
        keep(frame)
        if rc != PHX_CODEC_OK:
            raise Error("SVT-AV1 send_frame failed (code=" + String(rc) + ")")

    def send_raw_planes(
        self,
        y_addr: Int,
        y_stride: Int,
        u_addr: Int,
        u_stride: Int,
        v_addr: Int,
        v_stride: Int,
        pts: Int64,
    ) raises:
        var rc = pal_av1enc_send(
            self.handle,
            y_addr,
            Int32(y_stride),
            u_addr,
            Int32(u_stride),
            v_addr,
            Int32(v_stride),
            pts,
        )
        if rc != PHX_CODEC_OK:
            raise Error("SVT-AV1 send_raw_planes failed (code=" + String(rc) + ")")

    def flush(self) raises:
        var rc = pal_av1enc_flush(self.handle)
        if rc != PHX_CODEC_OK:
            raise Error("SVT-AV1 flush failed (code=" + String(rc) + ")")

    def receive_packet(mut self, draining: Bool = False) raises -> Optional[Packet]:
        var slots = List[Int64](length=5, fill=0)
        var rc = pal_av1enc_receive(
            self.handle, Int32(1 if draining else 0), Int(slots.unsafe_ptr())
        )
        if rc == PHX_CODEC_AGAIN or rc == PHX_CODEC_EOF:
            keep(slots)
            return None
        if rc != PHX_CODEC_OK:
            keep(slots)
            raise Error("SVT-AV1 receive_packet failed (code=" + String(rc) + ")")
        var pkt = _copy_encoded_packet(slots, self.timebase, self.group_id, self.object_id)
        if pkt.is_keyframe():
            self.group_id += 1
            self.object_id = 0
            pkt.group_id = self.group_id
            pkt.object_id = 0
        else:
            self.object_id += 1
        return pkt^


# ==================== H.264 Decoder & Encoder (OpenH264) ====================


struct H264Decoder(Movable):
    """RAII H.264/AVC video decoder backed by libopenh264 (BSD-2-Clause)."""

    var handle: Int
    var timebase: Rational64

    def __init__(
        out self, threads: Int = 0, timebase: Rational64 = Rational64(1, 90000)
    ) raises:
        var h = pal_h264dec_open(Int32(threads))
        if h == 0:
            raise Error("Failed to initialize H.264 decoder (libopenh264 unavailable)")
        self.handle = h
        self.timebase = timebase

    def __init__(out self, *, deinit move: Self):
        self.handle = move.handle
        self.timebase = move.timebase

    def __deinit__(deinit self):
        pal_h264dec_close(self.handle)

    def decode_annexb(
        self, data_addr: Int, byte_len: Int, pts: Int64
    ) raises -> Optional[VideoFrame]:
        var slots = List[Int64](length=9, fill=0)
        var rc = pal_h264dec_decode(
            self.handle, data_addr, UInt32(byte_len), pts, Int(slots.unsafe_ptr())
        )
        if rc == PHX_CODEC_AGAIN or rc == PHX_CODEC_EOF:
            keep(slots)
            return None
        if rc != PHX_CODEC_OK:
            keep(slots)
            if rc == PHX_CODEC_UNAVAIL:
                raise Error("H.264 decoder unavailable")
            return None
        return _copy_decoded_frame(slots, self.timebase)

    def flush(self) raises -> Optional[VideoFrame]:
        var slots = List[Int64](length=9, fill=0)
        var rc = pal_h264dec_flush(self.handle, Int(slots.unsafe_ptr()))
        if rc != PHX_CODEC_OK:
            keep(slots)
            return None
        return _copy_decoded_frame(slots, self.timebase)


struct H264Encoder(Movable):
    """RAII H.264/AVC video encoder backed by libopenh264 (BSD-2-Clause)."""

    var handle: Int
    var timebase: Rational64
    var group_id: UInt64
    var object_id: UInt64

    def __init__(
        out self,
        width: Int,
        height: Int,
        fps_num: Int = 30,
        fps_den: Int = 1,
        bitrate_bps: Int = 2000000,
        keyint: Int = 60,
        threads: Int = 0,
    ) raises:
        var h = pal_h264enc_open(
            Int32(width),
            Int32(height),
            Int32(fps_num),
            Int32(fps_den),
            Int32(bitrate_bps),
            Int32(keyint),
            Int32(threads),
        )
        if h == 0:
            raise Error("Failed to initialize H.264 encoder (libopenh264 unavailable or invalid config)")
        self.handle = h
        self.timebase = Rational64(Int64(fps_den), Int64(fps_num))
        self.group_id = 0
        self.object_id = 0

    def __init__(out self, *, deinit move: Self):
        self.handle = move.handle
        self.timebase = move.timebase
        self.group_id = move.group_id
        self.object_id = move.object_id

    def __deinit__(deinit self):
        pal_h264enc_close(self.handle)

    def encode_frame(mut self, ref frame: VideoFrame, pts: Int64) raises -> Optional[Packet]:
        if frame.format.pixel_format != PIX_YUV420P:
            raise Error("H.264 encoder requires YUV420p input frame")
        var slots = List[Int64](length=5, fill=0)
        var rc = pal_h264enc_encode(
            self.handle,
            frame.plane_addr(0),
            Int32(frame.p0.stride),
            frame.plane_addr(1),
            Int32(frame.p1.stride),
            frame.plane_addr(2),
            Int32(frame.p2.stride),
            pts,
            Int(slots.unsafe_ptr()),
        )
        keep(frame)
        if rc == PHX_CODEC_AGAIN:
            keep(slots)
            return None
        if rc != PHX_CODEC_OK:
            keep(slots)
            raise Error("OpenH264 encode_frame failed (code=" + String(rc) + ")")
        var pkt = _copy_encoded_packet(slots, self.timebase, self.group_id, self.object_id)
        if pkt.is_keyframe():
            self.group_id += 1
            self.object_id = 0
            pkt.group_id = self.group_id
            pkt.object_id = 0
        else:
            self.object_id += 1
        return pkt^
